//! Single-Engine Cooperative GPU Worker Thread.
//!
//! Owns the ONLY `Engine` + `Tokenizer` instance in the process (100% OOM-safe — never spawns a
//! second 16.3 GiB model!):
//! - Priority 1 (Foreground): user prompts, `.ikv` stitch mounting, and streaming decode run at
//!   100% native Metal speed with zero GPU contention whenever `fg_urgent` is set.
//! - Priority 2 (Idle Background Shadow Compiler): ONLY while foreground is completely idle
//!   (user typing, waiting on permission modal, or waiting on an approved child shell command),
//!   backs up foreground KV safely (capped at `<= 512 MiB` / `16K` tok; automatically pauses if
//!   active context exceeds the cap so foreground KV is NEVER clobbered!) and compiles queued /
//!   stale files into `.shadow-ikv/<hash>.ikv` in preemptible 256-token chunks (`< 200 ms` yield).

use crate::harness::shadow::{read_indexable_file, ShadowState, ShadowStore};
use crate::harness::telemetry::{fmt_tok_compact, TokenTelemetry};
use crate::ikv::{
    format_file_document, kv_bits_to_format, map_byte_span_to_tokens,
    pack_tokens_to_ikv_incremental_preemptible, stitch_ikv_into_kv256k, stitch_ikv_slice_dense,
    stitch_ikv_slice_kv256k, stitch_mounted_ikvs, MountedIkv, PackOutcome, SliceStitchStats,
};
use inkling::dspark::{self, DSpark, DS_MAX_SPEC};
use inkling::engine::{Engine, VerifyMoeOpt, E, EXT, HD, NKV, N_SLOT};
use inkling::kv256k::{DuoHeadConfig, Kv256kConfig, Kv256kPool, Kv256kSession};
use inkling::sampler::Sampler;
use inkling::spec::{filtered_target_dist, next_u01, AcceptPolicy, DualSamDrafter, TopKLogits, TreeSpec};
use inkling::tokenizer::Tokenizer;
use inkling::metal::{MTLBuffer, MTLCommandBuffer};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Safe RAM cap for foreground KV backup during idle background compilation (`512 MiB`).
const FG_BACKUP_MAX_BYTES: usize = 512 * 1024 * 1024;
/// Safe token cap for foreground KV backup (`16K` tokens).
const FG_BACKUP_MAX_TOKS: usize = 16384;
/// Preemptible chunk size for idle background `.ikv` compilation (`< 200 ms` yield granularity).
const IDLE_PACK_CHUNK_TOKS: usize = 256;

#[derive(Clone, Debug)]
pub struct WorkerConfig {
    pub model: String,
    pub ctx: usize,
    pub ctx_set: bool,
    pub kv_bits: u32,
    pub pool_bits: u32,
    pub effort: f32,
    pub max_new: usize,
    pub temp: f32,
    pub top_p: f32,
    pub no_shadow: bool,
    pub no_ikv: bool,
    pub sparse: bool,
    pub top_k_pages: usize,
    pub no_tools: bool,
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
    pub system_prompt: String,
}

/// Resolve `Engine::load` dense KV context ceiling (rounded to 64, strictly within 32-bit offsets).
/// `Engine::load` allocates KV lazily starting at 64 tokens (`max_ctx` only sizes the 4B/tok `toks` buffer).
pub fn resolve_engine_ctx(requested_ctx: usize, sparse: bool) -> usize {
    let raw = if sparse {
        requested_ctx.clamp(65536, 131072)
    } else {
        requested_ctx.clamp(8192, 262016)
    };
    (raw / 64).max(128) * 64
}

/// Full-attention pages the pool keeps on the GPU, of `n_pages` in all: all of them, at most 4200.
/// INK_IKV_HOT_PAGES=N keeps fewer. That frees GPU memory for experts on a card where they would not all fit (a
/// 12 GB card with a desktop on it and a pool of 131,072 tokens: 57 -> 96 tok/s), but it changes the answer: a
/// selected page that is not on the GPU is attended through its summary, not loaded. And a mount is slower (258k
/// tokens: 0.8 -> 3.9 s with 1024 pages).
pub fn sparse_hot_pages(n_pages: usize) -> usize {
    let cap = std::env::var("INK_IKV_HOT_PAGES").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n >= 64).unwrap_or(4200);
    n_pages.min(cap)
}

/// Memory limit of the `Kv256kPool` of a sparse session with this context (`Kv256kConfig::max_mem_bytes`).
pub fn sparse_pool_max_mem(sparse_ctx: usize, pool_bits: u32) -> usize {
    let pt = resolve_sparse_page_toks(sparse_ctx);
    let bits = if pool_bits == 3 { 3u32 } else { 4u32 };
    let n_pages = sparse_ctx.div_ceil(pt) + 8;
    let hot_pages = sparse_hot_pages(n_pages);
    let est = hot_pages * Kv256kPool::full_comp_page_bytes(pt, bits) + n_pages * Kv256kPool::summary_page_bytes_for(true) + (512usize << 20);
    est.clamp(1usize << 30, 6usize << 30)
}

/// Before `Engine::load` of a session whose context lives in a `Kv256kPool`: tell the engine what to keep free of
/// experts on a GPU with memory of its own. The engine would set aside room for dense fp16 K/V at its whole context
/// (4 GiB at 131,072 tokens) and nothing for the pool; such a session holds the pool and a short dense context (the
/// system prompt, and the scratch space of a cartridge that is not mounted from its pages: `mount_scratch_limit`).
/// INK_SPARSE_DENSE_CTX: that dense context in tokens (default 16384; 0: the engine's own accounting).
pub fn set_sparse_reserve(sparse_ctx: usize, pool_bits: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    let dense = std::env::var("INK_SPARSE_DENSE_CTX").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(16384);
    if dense == 0 || cfg!(target_os = "macos") { return; }
    inkling::engine::DENSE_RESERVE_CTX.store(dense, Relaxed);
    // (the pool's limit has 512 MiB for everything besides its pages and summaries; that part takes 256 MiB)
    inkling::engine::EXTRA_RESERVE_BYTES.store(sparse_pool_max_mem(sparse_ctx, pool_bits).saturating_sub(192 << 20), Relaxed);
}

/// Resolve `Kv256kPool` context length: honor explicit `-c` when launched with `--sparse`,
/// and default to at least `262144` when switching `/sparse` live from a smaller Dense default.
pub fn resolve_sparse_ctx(requested_ctx: usize, ctx_set: bool, started_sparse: bool) -> usize {
    let raw = if ctx_set && started_sparse {
        requested_ctx.clamp(16384, 1_048_576)
    } else {
        requested_ctx.max(262144)
    };
    raw.div_ceil(128) * 128
}

/// Resolve `Kv256kPool` page size (`page_toks`): keep finer 64-token pages up through 256K
/// (`<= 262_144`), and switch to 128-token pages only above 256K (512K–1M contexts).
pub fn resolve_sparse_page_toks(sparse_ctx: usize) -> usize {
    if sparse_ctx > 262_144 {
        128
    } else {
        64
    }
}

/// Resolve `Kv256kPool` `top_k_pages`: when `requested_top_k == 0` (auto), keep an identical
/// 8,192-token sharp far-attention budget (`128` at `page_toks = 64`, `64` at `page_toks = 128`);
/// otherwise clamp explicit overrides to `1..=128`.
pub fn resolve_sparse_top_k(requested_top_k: usize, page_toks: usize) -> usize {
    let pt = page_toks.max(1);
    if requested_top_k == 0 {
        (8192 / pt).clamp(1, 128)
    } else {
        requested_top_k.clamp(1, 128)
    }
}

#[derive(Clone, Debug)]
pub enum IkvChainSegment {
    /// Literal text injected before, between, or after `.ikv` slices (e.g. shell exit header,
    /// `echo =====` separator, or `[lines A..=B of N]` header).
    Literal(String),
    /// Byte-span slice `[byte_start..byte_end)` of raw file text backed by a fresh `.ikv` cartridge.
    Slice {
        rel_path: String,
        ikv_path: PathBuf,
        byte_start: usize,
        byte_end: usize,
        file_len: usize,
        file_ends_with_nl: bool,
        label: String,
        raw_fallback: String,
    },
}

#[derive(Clone, Debug)]
pub enum ToolResultItem {
    Text {
        tool: String,
        #[allow(dead_code)]
        target: String,
        body: String,
    },
    MountIkv {
        tool: String,
        rel_path: String,
        ikv_path: PathBuf,
    },
    MountIkvChain {
        tool: String,
        segments: Vec<IkvChainSegment>,
    },
}

#[derive(Clone, Debug)]
pub enum WorkerCmd {
    UserMessage { text: String },
    ToolResultsBatch { items: Vec<ToolResultItem> },
    MountFile {
        rel_path: String,
        abs_path: PathBuf,
        ikv_path: Option<PathBuf>,
    },
    PackNow,
    SetEffort(f32),
    SetTemp(f32),
    /// Toggle or explicitly switch KV backend (`Some(true)` = Kv256k-Sparse, `Some(false)` = Dense FP16, `None` = toggle).
    SetBackend(Option<bool>),
    ClearSession,
    Shutdown,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShadowWorkerStatus {
    Idle,
    Packing {
        rel_path: String,
        done_tok: usize,
        total_tok: usize,
    },
    PausedGpuActive,
    PausedCtxCap {
        fg_pos: usize,
    },
    Disabled,
}

#[derive(Clone, Debug)]
pub enum WorkerEvent {
    Ready {
        vocab: usize,
        max_ctx: usize,
        kv_mode_label: String,
    },
    BackendChanged {
        max_ctx: usize,
        kv_mode_label: String,
    },
    InitError(String),
    ShadowStatus(ShadowWorkerStatus),
    ShadowFilePacked {
        rel_path: String,
        tokens: usize,
        disk_bytes: u64,
        ms: f64,
    },
    Telemetry(TokenTelemetry),
    IkvMounted {
        rel_path: String,
        tokens: usize,
        stitch_ms: f64,
        disk_bytes: u64,
        from_tool: bool,
    },
    StreamStart,
    StreamDelta {
        thinking: String,
        text: String,
    },
    TurnComplete {
        thinking: String,
        text: String,
        native_tool_calls: Vec<(String, String)>,
        gen_toks: usize,
        gen_tps: f64,
        ttft_ms: f64,
        cancelled: bool,
        hit_max_new: bool,
    },
    Info(String),
    Error(String),
}

pub struct WorkerHandle {
    pub cmd_tx: Sender<WorkerCmd>,
    pub evt_rx: Receiver<WorkerEvent>,
    pub fg_urgent: Arc<AtomicBool>,
    pub cancel_gen: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl WorkerHandle {
    pub fn spawn(cfg: WorkerConfig, shadow: Arc<Mutex<ShadowStore>>) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();
        let (evt_tx, evt_rx) = mpsc::channel::<WorkerEvent>();
        let fg_urgent = Arc::new(AtomicBool::new(false));
        let cancel_gen = Arc::new(AtomicBool::new(false));

        let fg_flag = Arc::clone(&fg_urgent);
        let cancel_flag = Arc::clone(&cancel_gen);

        let join = std::thread::Builder::new()
            .name("inkling-gpu-worker".to_string())
            .spawn(move || {
                run_worker_thread(cfg, shadow, cmd_rx, evt_tx, fg_flag, cancel_flag);
            })
            .expect("spawn gpu worker thread");

        Self {
            cmd_tx,
            evt_rx,
            fg_urgent,
            cancel_gen,
            join: Some(join),
        }
    }

    pub fn send_fg(&self, cmd: WorkerCmd) {
        self.fg_urgent.store(true, Ordering::Release);
        let _ = self.cmd_tx.send(cmd);
    }

    pub fn send_bg_hint(&self, cmd: WorkerCmd) {
        let _ = self.cmd_tx.send(cmd);
    }

    pub fn request_cancel_generation(&self) {
        self.cancel_gen.store(true, Ordering::Release);
    }

    pub fn shutdown(mut self) {
        self.cancel_gen.store(true, Ordering::Release);
        self.fg_urgent.store(true, Ordering::Release);
        let _ = self.cmd_tx.send(WorkerCmd::Shutdown);
        if let Some(h) = self.join.take() {
            let _ = h.join();
        }
    }
}

// =============================================================================
// Bounded, Stride-Safe Foreground KV Backup (`<= 512 MiB` / `16K` tok)
// =============================================================================

struct FgKvBackup {
    fg_pos: usize,
    saved_swa_cap: usize,
    cs_and_swa: (Vec<u8>, Vec<u8>),
    kv_full_compact: Vec<u8>,
    toks: Vec<u32>,
}

impl FgKvBackup {
    /// Snapshot active foreground KV (`kv_full[0..fg_pos]` + `eng.snapshot()` + `toks[0..fg_pos]`)
    /// ONLY if it stays within `FG_BACKUP_MAX_BYTES` (512 MiB) and `FG_BACKUP_MAX_TOKS` (16K).
    /// Returns `None` if active foreground context exceeds the safe RAM cap.
    fn capture(eng: &Engine, fg_pos: usize) -> Option<Self> {
        if fg_pos == 0 || fg_pos > FG_BACKUP_MAX_TOKS {
            return None;
        }
        let n_swa = eng.slot_kind.iter().filter(|k| k.0).count();
        let n_full = N_SLOT - n_swa;
        let eb = if eng.kv8 { 1usize } else { 2usize };
        let full_bytes = n_full * 2 * NKV * fg_pos * HD * eb;
        let swa_bytes = eng.kv_swa.borrow().length();
        let cs_bytes = eng.cs.length();
        let total = full_bytes
            .saturating_add(swa_bytes)
            .saturating_add(cs_bytes);
        if total > FG_BACKUP_MAX_BYTES {
            return None;
        }

        let saved_swa_cap = eng.swa_cap.get();
        let cs_and_swa = eng.snapshot();

        let full_cap = eng.full_cap.get();
        let mut kv_full_compact = vec![0u8; full_bytes];
        let row_bytes = fg_pos * HD * eb;
        let stride_bytes = full_cap * HD * eb;
        {
            let fkv = eng.kv_full.borrow();
            let src = fkv.contents().as_ptr() as *const u8;
            let dst = kv_full_compact.as_mut_ptr();
            for blk in 0..(n_full * 2 * NKV) {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.add(blk * stride_bytes),
                        dst.add(blk * row_bytes),
                        row_bytes,
                    );
                }
            }
        }

        let mut toks = Vec::with_capacity(fg_pos);
        for i in 0..fg_pos {
            toks.push(eng.token_at(i));
        }

        Some(Self {
            fg_pos,
            saved_swa_cap,
            cs_and_swa,
            kv_full_compact,
            toks,
        })
    }

    /// Restore foreground KV state cleanly back into `eng`, handling any `swa_cap` / `full_cap`
    /// growth that occurred while background shadow packing ran. Drops backup RAM immediately.
    fn restore(self, eng: &Engine) {
        eng.reserve(self.fg_pos.max(1), false);
        let n_swa = eng.slot_kind.iter().filter(|k| k.0).count();
        let n_full = N_SLOT - n_swa;
        let eb = if eng.kv8 { 1usize } else { 2usize };

        let cur_swa_cap = eng.swa_cap.get();
        if cur_swa_cap == self.saved_swa_cap {
            eng.restore(&self.cs_and_swa);
        } else {
            // `swa_cap` grew from `< EXT` to a larger capacity; since `fg_pos <= saved_swa_cap < EXT`,
            // every live SWA position `p < fg_pos` maps identically (`p % cap == p`) in each block!
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.cs_and_swa.0.as_ptr(),
                    eng.cs.contents().as_ptr() as *mut u8,
                    self.cs_and_swa.0.len(),
                );
                let skv = eng.kv_swa.borrow();
                let src = self.cs_and_swa.1.as_ptr();
                let dst = skv.contents().as_ptr() as *mut u8;
                let old_stride = self.saved_swa_cap * HD * eb;
                let new_stride = cur_swa_cap * HD * eb;
                for blk in 0..(n_swa * 2 * NKV) {
                    std::ptr::copy_nonoverlapping(
                        src.add(blk * old_stride),
                        dst.add(blk * new_stride),
                        old_stride,
                    );
                }
            }
        }

        let cur_full_cap = eng.full_cap.get();
        let row_bytes = self.fg_pos * HD * eb;
        let stride_bytes = cur_full_cap * HD * eb;
        {
            let fkv = eng.kv_full.borrow();
            let src = self.kv_full_compact.as_ptr();
            let dst = fkv.contents().as_ptr() as *mut u8;
            for blk in 0..(n_full * 2 * NKV) {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.add(blk * row_bytes),
                        dst.add(blk * stride_bytes),
                        row_bytes,
                    );
                }
            }
        }

        eng.set_tokens(0, &self.toks);
    }
}

// =============================================================================
// Foreground Session Helpers
// =============================================================================

struct FgState {
    pos: usize,
    pending: Option<u32>,
    /// True if the previous assistant turn stopped early (Ctrl+C or max_new) without emitting EOS,
    /// so we should emit `<|end_message|>` before opening the next user/system turn.
    needs_close_model: bool,
    initialized: bool,
    pinned_first_user: bool,
    effort: f32,
    temp: f32,
    telemetry: TokenTelemetry,
    backup: Option<FgKvBackup>,
}

impl FgState {
    fn new(max_ctx: usize, effort: f32, temp: f32) -> Self {
        Self {
            pos: 0,
            pending: None,
            needs_close_model: false,
            initialized: false,
            pinned_first_user: false,
            effort,
            temp,
            telemetry: TokenTelemetry::new(max_ctx),
            backup: None,
        }
    }

    fn ensure_restored(&mut self, eng: &Engine) {
        if let Some(bk) = self.backup.take() {
            bk.restore(eng);
        }
    }

    fn clear(&mut self, eng: &Engine) {
        self.backup = None;
        self.pos = 0;
        self.pending = None;
        self.needs_close_model = false;
        self.initialized = false;
        self.pinned_first_user = false;
        self.telemetry.clear();
        eng.reset();
    }
}

pub(crate) fn format_effort(e: f32) -> String {
    let clamped = e.clamp(0.0, 1.0);
    if clamped == 0.0 {
        "0".to_string()
    } else {
        format!("{clamped:.2}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string()
    }
}

fn build_initial_system_text(system_prompt: &str, effort: f32, no_tools: bool) -> String {
    let eff = format_effort(effort);
    let tool_specs = if no_tools {
        crate::harness::tools::build_tool_declare_json_read_only()
    } else {
        crate::harness::tools::build_tool_declare_json()
    };
    format!(
        "<|message_system|>tool_declare<|content_xml|>{tool_specs}<|end_message|>\
         <|message_system|><|content_text|>{system_prompt}<|end_message|>\
         <|message_system|><|content_text|>Thinking effort level: {eff}<|end_message|>"
    )
}

pub(crate) struct SparseBackend<'a> {
    pub(crate) pool: Kv256kPool<'a>,
    pub(crate) sess: Kv256kSession,
}

const DEFAULT_WS_3P_PATCH: &str = "ws_3pass_loopcd.ipatch";
const DEFAULT_WS_2P_PATCH: &str = "ws_2pass_p0_loopcd.ipatch";
const DEFAULT_THINK_EXP_BIAS_NAME: &str = "think_eff_exp_bias.f32";

/// Load Mechanistic Thinking-Only `L17` Effort/Density-Circuit steering (`0.000000` outside `<|content_thinking|>`).
/// Falls back automatically to the built-in 9 KiB L17 vector when no file is on disk.
/// Returns a compact telemetry tag (e.g. `L17c(5.0)`) when active.
pub(crate) fn apply_think_compress(
    eng: &Engine,
    tk: &Tokenizer,
    scale: f32,
    dir_path: Option<&str>,
    coda_only: bool,
) -> Option<String> {
    if scale.abs() < 1e-6 {
        return None;
    }
    match inkling::models::load_think_effort_l17(dir_path) {
        Ok((dir, src)) => {
            let think_id = tk.encode("<|content_thinking|>", true).last().copied().unwrap_or(0);
            let end_msg_id = tk.encode("<|end_message|>", true).last().copied().unwrap_or(0);
            let text_id = tk.encode("<|content_text|>", true).last().copied().unwrap_or(0);
            eng.set_think_steer_l17_dir(Some(&dir), !coda_only);
            eng.think_steer_cfg.set(inkling::engine::ThinkSteerCfg {
                scale,
                think_id,
                end_msg_id,
                text_id,
            });
            eprintln!(
                "[spec] enabled Thinking-Only L17 compression ({}, scale={scale:.2}, dir=`{src}`, 0.000% outside thinking)",
                if coda_only { "L17-Coda" } else { "L17-AllPass" }
            );
            let tag = if coda_only {
                format!("L17c({scale:.1})")
            } else {
                format!("L17({scale:.1})")
            };
            Some(tag)
        }
        Err(e) => {
            eprintln!("[spec] warning: {e}; disabled");
            None
        }
    }
}

/// Optional speculative decoding runtime (`DSpark` + `.ikv`-aware `DualSamDrafter` + opt-in Turbo & LoopCD Weight-Space presets).
pub(crate) struct SpecRuntime {
    pub(crate) dspark: DSpark,
    pub(crate) sam: DualSamDrafter,
    pub(crate) spec_k: usize,
    pub(crate) use_tree4: bool,
    pub(crate) verify_moe: VerifyMoeOpt,
    pub(crate) per_stage_moe: Option<[VerifyMoeOpt; 5]>,
    pub(crate) amateur_coda_moe: Option<VerifyMoeOpt>,
    pub(crate) dn_q4: bool,
    pub(crate) n_pass: usize,
    pub(crate) skip_pass0: bool,
    pub(crate) use_bridge: bool,
    pub(crate) ws_pb_bytes: Option<Vec<u8>>,
    pub(crate) label: String,
}

impl SpecRuntime {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load(
        eng: &Engine,
        path: &str,
        max_ctx: usize,
        spec_k: usize,
        turbo: &str,
        ws_patch_opt: Option<&str>,
        n_pass_opt: usize,
        think_exp_bias: f32,
        think_exp_bias_path: Option<&str>,
    ) -> Result<Self, String> {
        let mut dspark = DSpark::load(eng, path, max_ctx, true)?;
        let mut verify_moe = VerifyMoeOpt::exact();
        let mut per_stage_moe: Option<[VerifyMoeOpt; 5]> = None;
        let mut amateur_coda_moe: Option<VerifyMoeOpt> = None;
        let mut dn_q4 = false;
        let mut dn_q4_wht = false;
        let mut use_row_gain = false;
        let mut use_ds_calib = false;
        let mut preset_tree4 = false;
        let mut preset_k = 0usize;
        let preset_n_pass = inkling::engine::N_PASS;
        let mut preset_skip_p0 = false;
        let mut default_patch: Option<&str> = None;
        let mode = turbo.trim().to_ascii_lowercase();
        let label = match mode.as_str() {
            "" | "off" | "lossless" => "DSpark".to_string(),
            "clean" => {
                // Zero weight quant loss & 100% exact rejection sampling at temp=1.0; SpecMoE b12(pin3) decoupled k2=8.
                dspark.accept_policy = AcceptPolicy::exact();
                dspark.draft_temp_scale = 1.0;
                verify_moe.topk = 8;
                verify_moe.budget = 12;
                verify_moe.pin_k = 3;
                verify_moe.renorm_k2 = 8;
                verify_moe.renorm_damp_pct = 100;
                dn_q4 = false;
                preset_k = 3;
                "Turbo(clean)".to_string()
            }
            "ws-imat" => {
                // Highest-fidelity weight-space preset: Top-8 EXACT MoE + LoopCD imatrix+MSE dnQ4 (no WHT, no MoE pruning!) + 100% exact rejection sampling!
                dspark.accept_policy = AcceptPolicy::exact();
                dspark.draft_temp_scale = 0.55;
                verify_moe = VerifyMoeOpt::exact();
                dn_q4 = true;
                dn_q4_wht = false;
                use_row_gain = false;
                default_patch = Some(DEFAULT_WS_3P_PATCH);
                preset_k = 3;
                "WS(imat)".to_string()
            }
            "ws-clean" | "w1q" => {
                // 3-Pass Batch-Invariant Stage-Mass (Clean): Prelude & Coda 100% exact Top-8, Pass 0/1/2 = [m60, m75, m80] (damp=50%)
                // + QuaRot WHT32 dnQ4 + AdaptiveK + 100% exact rejection sampling (`dt=1.00`)!
                let ex = VerifyMoeOpt::exact();
                let m60 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 60, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
                let m75 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 75, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
                let m80 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 3, mass_pct: 80, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
                dspark.accept_policy = AcceptPolicy::exact();
                dspark.draft_temp_scale = 1.00;
                verify_moe = ex;
                per_stage_moe = Some([ex, m60, m75, m80, ex]);
                dn_q4 = true;
                dn_q4_wht = true;
                use_row_gain = false;
                default_patch = None;
                preset_k = 0; // M5 Pro AdaptiveK (K=3 at 128K, K=4..6 on coding/reasoning!)
                "WS3P(clean)".to_string()
            }
            "ws3p" | "ws3p-exact" => {
                // Flagship 3-Pass Batch-Invariant Stage-Mass: ALL 3 recurrent passes intact (0 Pass-0 skip, 0 bridge error!),
                // Stage[m85, tk2(d50), m70, m75, m85] + QuaRot WHT32 dnQ4 + AdaptiveK + 100% exact rejection sampling (`dt=1.00`)!
                let m85 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 3, mass_pct: 85, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
                let tk2 = VerifyMoeOpt { topk: 2, budget: 0, pin_k: 0, mass_pct: 0, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
                let m70 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 70, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
                let m75 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 75, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
                dspark.accept_policy = AcceptPolicy::exact();
                dspark.draft_temp_scale = 1.00;
                verify_moe = m85;
                per_stage_moe = Some([m85, tk2, m70, m75, m85]);
                dn_q4 = true;
                dn_q4_wht = true;
                use_row_gain = false;
                use_ds_calib = false;
                default_patch = None;
                preset_k = 0;
                "WS3P(mass)".to_string()
            }
            "ws3p-ears" | "ws3p-lcd" => {
                // Aggressive 3-Pass LoopCD Stack with SAM-Gated EARS (faster for short code/chat; use ws3p/ws-clean for 3K+ long prose).
                dspark.accept_policy = AcceptPolicy::ears_with_alpha(1.2, 2.5);
                dspark.draft_temp_scale = 0.50;
                verify_moe.topk = 8;
                verify_moe.budget = 10;
                verify_moe.pin_k = 2;
                verify_moe.renorm_k2 = 8;
                verify_moe.renorm_damp_pct = 100;
                dn_q4 = true;
                dn_q4_wht = true;
                use_row_gain = true;
                use_ds_calib = mode == "ws3p-lcd" || eng.loopcd_cfg().is_enabled();
                default_patch = Some(DEFAULT_WS_3P_PATCH);
                preset_k = 3;
                if mode == "ws3p-lcd" && !eng.loopcd_cfg().is_enabled() {
                    eng.set_loopcd(inkling::loopcd::LoopCdCfg::hidden(0.5));
                }
                if mode == "ws3p-lcd" {
                    "WS3P+LCDh".to_string()
                } else {
                    "WS3P(ears)".to_string()
                }
            }
            "ws2p" => {
                // Flagship Warm-Start 2-Pass (`WS2P-P0 v3`): Skip Pass 0 -> Plato's Key Procrustes+Ridge P0-Bridge -> Pass 1 + Pass 2 + Coda (36v!)
                // + 100% Batch-Invariant mass=75%(min2, damp=50%) + QuaRot WHT32 + AlphaEdit + In-Dist Coda pb + AdaptiveK (`dt=1.00`, 100% exact rejection sampling)!
                dspark.accept_policy = AcceptPolicy::exact();
                dspark.draft_temp_scale = 1.00;
                verify_moe = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 75, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
                dn_q4 = true;
                dn_q4_wht = true;
                use_row_gain = false;
                preset_skip_p0 = true;
                default_patch = Some(DEFAULT_WS_2P_PATCH);
                preset_k = 0; // M5 Pro cost-aware AdaptiveK (K=3 on 128K prose, K=4..6 on high-acceptance code -> 115-140 tok/s!)
                "WS2P-P0".to_string()
            }
            "ws2p-exact" | "ws2p-clean" => {
                // Ultra-high-fidelity WS2P-P0 v3: Prelude & Coda 100% exact Top-8, Pass 1/2 batch-invariant mass=75%/80% + AdaptiveK (`dt=1.00`)!
                let ex = VerifyMoeOpt::exact();
                let m75 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 75, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
                let m80 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 3, mass_pct: 80, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
                dspark.accept_policy = AcceptPolicy::exact();
                dspark.draft_temp_scale = 1.00;
                verify_moe = ex;
                per_stage_moe = Some([ex, ex, m75, m80, ex]);
                dn_q4 = true;
                dn_q4_wht = true;
                use_row_gain = false;
                preset_skip_p0 = true;
                default_patch = Some(DEFAULT_WS_2P_PATCH);
                preset_k = 0;
                "WS2P-P0(clean)".to_string()
            }
            "ws2p-tree" => {
                // DFlash-2-inspired Width-2 tree4 (`0 -> {1,2}, 1 -> 3`) preset for low-acceptance 128K+ prose!
                let ex = VerifyMoeOpt::exact();
                let m75 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 75, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
                let m80 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 3, mass_pct: 80, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
                dspark.accept_policy = AcceptPolicy::exact();
                dspark.draft_temp_scale = 1.00;
                verify_moe = ex;
                per_stage_moe = Some([ex, ex, m75, m80, ex]);
                dn_q4 = true;
                dn_q4_wht = true;
                use_row_gain = false;
                preset_skip_p0 = true;
                preset_tree4 = true;
                default_patch = Some(DEFAULT_WS_2P_PATCH);
                preset_k = 3;
                "WS2P-P0(tree4)".to_string()
            }
            "ws2p-top8" => {
                // Warm-Start 2-Pass (`WS2P-P0`) with ZERO MoE pruning (exact Top-8 + QuaRot WHT32 + AlphaEdit + AdaptiveK, dt=1.00)!
                dspark.accept_policy = AcceptPolicy::exact();
                dspark.draft_temp_scale = 1.00;
                verify_moe = VerifyMoeOpt::exact();
                dn_q4 = true;
                dn_q4_wht = true;
                use_row_gain = false;
                preset_skip_p0 = true;
                default_patch = Some(DEFAULT_WS_2P_PATCH);
                preset_k = 0;
                "WS2P-P0(top8)".to_string()
            }
            "ws2p-stage" => {
                // Warm-Start 2-Pass (`WS2P-P0 v3`) Stage-Differential Batch-Invariant [m85, -, m70, m75, m85] + QuaRot WHT32 + AlphaEdit + AdaptiveK (`dt=1.00`)!
                let ex = VerifyMoeOpt::exact();
                let m85 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 3, mass_pct: 85, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
                let m75 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 75, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
                let m70 = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 70, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
                let am_tk4 = VerifyMoeOpt { topk: 4, budget: 0, pin_k: 0, mass_pct: 0, renorm_k2: 8, renorm_damp_pct: 65, root_pin: 0 };
                dspark.accept_policy = AcceptPolicy::exact();
                dspark.draft_temp_scale = 1.00;
                verify_moe = m85;
                per_stage_moe = Some([m85, ex, m70, m75, m85]);
                amateur_coda_moe = Some(am_tk4);
                dn_q4 = true;
                dn_q4_wht = true;
                use_row_gain = false;
                preset_skip_p0 = true;
                default_patch = Some(DEFAULT_WS_2P_PATCH);
                preset_k = 0;
                "WS2P-P0(stage)".to_string()
            }
            "ws2p-fast" => {
                // Warm-Start 2-Pass (`WS2P-P0 v3`) max speed: batch-invariant mass=70%(min2, damp=50%) + QuaRot WHT32 + AlphaEdit + AdaptiveK (dt=1.00)!
                dspark.accept_policy = AcceptPolicy::exact();
                dspark.draft_temp_scale = 1.00;
                verify_moe = VerifyMoeOpt { topk: 8, budget: 0, pin_k: 2, mass_pct: 70, renorm_k2: 8, renorm_damp_pct: 50, root_pin: 0 };
                dn_q4 = true;
                dn_q4_wht = true;
                use_row_gain = false;
                preset_skip_p0 = true;
                default_patch = Some(DEFAULT_WS_2P_PATCH);
                preset_k = 0;
                "WS2P-P0(fast)".to_string()
            }
            "safe" => {
                dspark.accept_policy = AcceptPolicy::ears_with_alpha(1.2, 2.5);
                dspark.draft_temp_scale = 0.50;
                preset_k = 3;
                "Turbo(safe)".to_string()
            }
            "balanced" => {
                dspark.accept_policy = AcceptPolicy::typical(0.03, 0.15);
                dspark.draft_temp_scale = 0.50;
                verify_moe.topk = 5;
                verify_moe.renorm_k2 = 8;
                verify_moe.renorm_damp_pct = 100;
                dn_q4 = true;
                dn_q4_wht = true;
                preset_k = 3;
                "Turbo(balanced)".to_string()
            }
            "fast" => {
                dspark.accept_policy = AcceptPolicy::ears_with_alpha(1.2, 2.5);
                dspark.draft_temp_scale = 0.50;
                verify_moe.topk = 8;
                verify_moe.budget = 10;
                verify_moe.pin_k = 2;
                verify_moe.renorm_k2 = 8;
                verify_moe.renorm_damp_pct = 100;
                dn_q4 = true;
                dn_q4_wht = true;
                preset_k = 3;
                "Turbo(fast)".to_string()
            }
            "max" => {
                dspark.accept_policy = AcceptPolicy::ears_with_alpha(1.3, 3.0);
                dspark.draft_temp_scale = 0.40;
                verify_moe.topk = 8;
                verify_moe.budget = 8;
                verify_moe.pin_k = 2;
                verify_moe.renorm_k2 = 8;
                verify_moe.renorm_damp_pct = 100;
                dn_q4 = true;
                dn_q4_wht = true;
                preset_k = 4;
                "Turbo(max)".to_string()
            }
            other => {
                return Err(format!(
                    "unknown --turbo mode `{other}` (expected lossless|clean|ws-clean|ws3p|ws3p-lcd|ws2p|ws2p-exact|safe|balanced|fast|max)"
                ))
            }
        };

        let eff_n_pass = if n_pass_opt > 0 {
            n_pass_opt.clamp(1, inkling::engine::N_PASS)
        } else {
            preset_n_pass
        };
        let resolved_patch = default_patch.map(|dp| {
            inkling::models::find_sidecar(&[dp]).unwrap_or_else(|| {
                inkling::models::canonical_models_dir()
                    .join(dp)
                    .to_string_lossy()
                    .to_string()
            })
        });
        let patch_path_eff = ws_patch_opt.or(resolved_patch.as_deref());
        let mut use_bridge = false;
        let mut eff_skip_p0 = preset_skip_p0;
        let mut ws_pb_bytes: Option<Vec<u8>> = None;

        if let Some(pp) = patch_path_eff {
            let patch = inkling::ws_edit::WsPatch::load(std::path::Path::new(pp))
                .map_err(|e| format!("load ws-patch `{pp}`: {e}"))?;
            eprintln!("[spec] loaded LoopCD ws-patch `{pp}` ({})", patch.summary());
            eng.restore_pb();
            for p in &patch.pb_patches {
                if p.is_bf16 {
                    eng.patch_pb_bf16(p.pb_off, &p.vals);
                } else {
                    eng.patch_pb_f32(p.pb_off, &p.vals);
                }
            }
            if !patch.pb_patches.is_empty() {
                ws_pb_bytes = Some(eng.snapshot_pb());
                eng.restore_pb();
            }
            if let Some(ref br) = patch.bridge {
                let is_p0 = br.b0_w_f16.len() == E * E;
                if is_p0 {
                    eff_skip_p0 = true;
                    eng.set_ws_bridge(Some(br));
                    eng.set_ws_bridge_active(false);
                    use_bridge = true;
                } else if eff_n_pass == 2 {
                    eng.set_ws_bridge(Some(br));
                    eng.set_ws_bridge_active(false);
                    use_bridge = true;
                }
            }
            if use_ds_calib {
                if let Some(ref dc) = patch.dspark_calib {
                    dspark.apply_loopcd_calib(eng, dc);
                }
            }
            if dn_q4 {
                let imat = if dn_q4_wht { None } else { patch.imatrix.as_deref() };
                let rg = if use_row_gain { patch.row_gain.as_deref() } else { None };
                eng.init_moe_down_q4_full(
                    true,
                    dn_q4_wht,
                    imat,
                    rg,
                    patch.alphaedit_dn.as_ref(),
                );
                eng.set_moe_down_q4(false);
            }
        } else if dn_q4 {
            eng.init_moe_down_q4_full(true, dn_q4_wht, None, None, None);
            eng.set_moe_down_q4(false);
        }

        if think_exp_bias.abs() >= 1e-6 {
            let resolved_bp = inkling::models::find_sidecar(&[DEFAULT_THINK_EXP_BIAS_NAME])
                .unwrap_or_else(|| {
                    inkling::models::canonical_models_dir()
                        .join(DEFAULT_THINK_EXP_BIAS_NAME)
                        .to_string_lossy()
                        .to_string()
                });
            let bp = think_exp_bias_path.unwrap_or(&resolved_bp);
            let exp_bytes = inkling::engine::N_PHYS * inkling::engine::NEXP * 4;
            match std::fs::read(bp) {
                Ok(bytes) if bytes.len() == exp_bytes => {
                    let delta: Vec<f32> = bytes
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                        .collect();
                    if let Some(ref b) = ws_pb_bytes {
                        eng.load_pb_bytes(b);
                    } else {
                        eng.restore_pb();
                    }
                    for ip in 6..inkling::engine::N_PHYS {
                        let mut cur = eng.read_pb_f32(eng.layers[ip].exp_bias, inkling::engine::NEXP);
                        for e in 0..inkling::engine::NEXP {
                            cur[e] += think_exp_bias * delta[ip * inkling::engine::NEXP + e];
                        }
                        eng.patch_pb_f32(eng.layers[ip].exp_bias, &cur);
                    }
                    ws_pb_bytes = Some(eng.snapshot_pb());
                    eng.restore_pb();
                    eprintln!(
                        "[spec] enabled 0.00 ms Effort-Expert exp_bias (scale={think_exp_bias:.2}, path=`{bp}`)"
                    );
                }
                Ok(bytes) => eprintln!(
                    "[spec] warning: think-exp-bias `{bp}` has {} bytes (expected {exp_bytes}); disabled",
                    bytes.len()
                ),
                Err(e) => eprintln!("[spec] warning: cannot read think-exp-bias `{bp}`: {e}; disabled"),
            }
        }

        let eff_k = if spec_k > 0 { spec_k.clamp(1, DS_MAX_SPEC) } else { preset_k };
        let use_tree4 = spec_k == 0 && preset_tree4;
        let sam_k = if eff_k == 0 { DS_MAX_SPEC } else { eff_k };
        Ok(Self {
            dspark,
            sam: DualSamDrafter::new(6, sam_k),
            spec_k: eff_k,
            use_tree4,
            verify_moe,
            per_stage_moe,
            amateur_coda_moe,
            dn_q4,
            n_pass: eff_n_pass,
            skip_pass0: eff_skip_p0,
            use_bridge,
            ws_pb_bytes,
            label,
        })
    }

    /// Enable `WS2P-P0` (`skip_pass0 + P0-Bridge` ONLY; exact Q8/Q5 weights, exact Top-8 MoE, unmodified `pb`)
    /// during live multi-turn prefill so Turn 2..N tool-result prefills NEVER read unpopulated Pass-0 KV slots
    /// skipped by previous `WS2P-P0` decode turns! (Bonus: ~25% faster multi-turn prefill too!)
    pub(crate) fn enter_prefill(&self, eng: &Engine) {
        if self.skip_pass0 {
            eng.skip_pass0.set(true);
            eng.set_ws_bridge_active(self.use_bridge);
        }
    }

    /// Restore exact 3-pass state right after live prefill (keeps background `.ikv` packing 100% exact 3-pass!).
    pub(crate) fn leave_prefill(&self, eng: &Engine) {
        if self.skip_pass0 {
            eng.skip_pass0.set(false);
            eng.set_ws_bridge_active(false);
        }
    }

    /// Enable decode-only weight-space edits (`dnQ4`, `n_pass`, `skip_pass0`, `ReplaceMe`/P0 bridge, `per_stage_moe`, `pb_patches`) right before decode.
    pub(crate) fn enter_decode(&self, eng: &Engine) {
        if let Some(ref b) = self.ws_pb_bytes {
            eng.load_pb_bytes(b);
        }
        eng.set_moe_down_q4(self.dn_q4);
        eng.n_pass_override.set(self.n_pass);
        eng.skip_pass0.set(self.skip_pass0);
        eng.per_stage_moe.set(self.per_stage_moe);
        eng.amateur_coda_moe.set(self.amateur_coda_moe);
        eng.set_ws_bridge_active(self.use_bridge);
    }

    /// Restore 100% exact 3-pass unmodified engine weights right after decode (keeps prefill & `.ikv` packing 100% exact!).
    pub(crate) fn leave_decode(&self, eng: &Engine) {
        eng.set_moe_down_q4(false);
        eng.n_pass_override.set(inkling::engine::N_PASS);
        eng.skip_pass0.set(false);
        eng.per_stage_moe.set(None);
        eng.amateur_coda_moe.set(None);
        eng.set_ws_bridge_active(false);
        if self.ws_pb_bytes.is_some() {
            eng.restore_pb();
        }
    }

    pub(crate) fn reset(&mut self) {
        self.dspark.reset();
        self.sam.clear();
    }

    pub(crate) fn sample_top64(eng: &Engine, tk: &TopKLogits, temp: f32, top_p: f32, rng: &mut u64) -> u32 {
        if temp <= 0.0 || tk.k == 0 {
            return tk.ids[0];
        }
        let probs = filtered_target_dist(
            tk,
            temp,
            top_p,
            crate::harness::INKLING_DEFAULT_TOP_K,
            eng.effective_decode_softcap(),
        );
        let u = next_u01(rng);
        let mut acc = 0.0f32;
        for &(id, p) in &probs {
            acc += p;
            if u <= acc {
                return id;
            }
        }
        probs.last().map_or(tk.ids[0], |&(id, _)| id)
    }
}

/// Append-prefill `toks` into `Kv256k-Sparse` while streaming all 4 target visits into `DSpark`!
#[allow(clippy::too_many_arguments)]
pub(crate) fn sparse_prefill_with_dspark(
    eng: &Engine,
    sb: &mut SparseBackend<'_>,
    sr: &mut SpecRuntime,
    toks: &[u32],
    logits_end: bool,
    temp: f32,
    top_p: f32,
    rng: &mut u64,
) -> Result<Option<u32>, String> {
    if toks.is_empty() {
        return Ok(None);
    }
    let bulk_len = if logits_end { toks.len() - 1 } else { toks.len() };
    if bulk_len > 0 {
        if bulk_len >= 16 && sb.pool.cfg.chunk_cap >= 64 && std::env::var("INK_KV256K_NO_CHUNK_PF").is_err() {
            sb.pool.prefill_append_chunked_with_taps(
                &mut sb.sess,
                &toks[..bulk_len],
                sb.pool.cfg.chunk_cap,
                |tb, t, p0| {
                    sr.dspark.ingest_context_kv(eng, tb, t, 0, t, p0, false);
                },
            )?;
        } else {
            for ch in toks[..bulk_len].chunks(8) {
                let p0 = sb.sess.pos;
                let _ = sb.pool.verify_tokens(&mut sb.sess, ch, true)?;
                sb.pool.commit_verify(&mut sb.sess, p0, ch.len())?;
                if let Some(tb) = sb.pool.verify_taps_buf() {
                    sr.dspark.ingest_context_kv(eng, tb, 8, 0, ch.len(), p0, false);
                }
            }
        }
    }
    if logits_end {
        let last_t = toks[toks.len() - 1];
        let p_last = sb.sess.pos;
        let (top64, _) = sb.pool.verify_tokens(&mut sb.sess, &[last_t], true)?;
        sb.pool.commit_verify(&mut sb.sess, p_last, 1)?;
        if let Some(tb) = sb.pool.verify_taps_buf() {
            sr.dspark.ingest_context_kv(eng, tb, 8, 0, 1, p_last, true);
        }
        return Ok(Some(SpecRuntime::sample_top64(eng, &top64[0], temp, top_p, rng)));
    }
    Ok(None)
}

enum PrefillFirst {
    Greedy(u32),
    Logits(Vec<f32>),
    DenseEngine(u32),
}

/// Prefill `toks` (preceded by any pending sampled token) at `fg.pos`, advancing `fg.pos`.
/// If `logits_end` is true, computes logits / argmax for the last token.
#[allow(clippy::too_many_arguments)]
fn fg_prefill(
    eng: &Engine,
    mut sparse: Option<&mut SparseBackend<'_>>,
    mut spec_rt: Option<&mut SpecRuntime>,
    fg: &mut FgState,
    toks: &[u32],
    is_sys: bool,
    logits_end: bool,
    temp: f32,
    top_p: f32,
) -> Result<Option<PrefillFirst>, String> {
    let mut all: Vec<u32> = fg.pending.take().into_iter().collect();
    let pending_added = all.len();
    all.extend_from_slice(toks);
    if all.is_empty() {
        return Ok(None);
    }

    if let Some(sr) = spec_rt.as_deref_mut() {
        if !toks.is_empty() {
            sr.sam.add_static_tokens(toks);
        }
        let mut rng = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(42)
            ^ (fg.pos as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let first_opt = if let Some(sb) = sparse.as_deref_mut() {
            let end = fg.pos + all.len();
            if end + 4 >= sb.pool.cfg.max_ctx {
                return Err(format!(
                    "context window full ({end} / {} tok); run /clear to reset session",
                    sb.pool.cfg.max_ctx
                ));
            }
            sr.enter_prefill(eng);
            let res = sparse_prefill_with_dspark(eng, sb, sr, &all, logits_end, temp, top_p, &mut rng);
            sr.leave_prefill(eng);
            let f = res?;
            fg.pos = sb.sess.pos;
            f
        } else {
            let end = fg.pos + all.len();
            if end + 4 >= eng.max_ctx {
                return Err(format!(
                    "context window full ({end} / {} tok); run /clear to reset session",
                    eng.max_ctx
                ));
            }
            sr.enter_prefill(eng);
            let f = dspark::prefill_dense_append_with_dspark(
                eng,
                &mut sr.dspark,
                fg.pos,
                &all,
                logits_end,
                temp,
                top_p,
                crate::harness::INKLING_DEFAULT_TOP_K,
                &mut rng,
            );
            sr.leave_prefill(eng);
            fg.pos = end;
            f
        };
        if logits_end {
            sr.sam.prime_cursors(&all[all.len().saturating_sub(32)..]);
        }
        let new_non_pending = all.len().saturating_sub(pending_added);
        if is_sys {
            fg.telemetry.sys_tok += new_non_pending;
        } else {
            fg.telemetry.raw_text_tok += new_non_pending;
        }
        return Ok(first_opt.map(PrefillFirst::Greedy));
    }

    if let Some(sb) = sparse.as_deref_mut() {
        let end = fg.pos + all.len();
        if end + 4 >= sb.pool.cfg.max_ctx {
            return Err(format!(
                "context window full ({end} / {} tok); run /clear to reset session",
                sb.pool.cfg.max_ctx
            ));
        }
        let mut out_first: Option<PrefillFirst> = None;
        let use_chunk = all.len() >= 16
            && sb.pool.cfg.chunk_cap >= 64
            && std::env::var("INK_KV256K_NO_CHUNK_PF").is_err();
        if use_chunk {
            let bulk_len = if logits_end { all.len() - 1 } else { all.len() };
            if bulk_len > 0 {
                sb.pool
                    .prefill_append_chunked(&mut sb.sess, &all[..bulk_len], sb.pool.cfg.chunk_cap)?;
            }
            if logits_end {
                let last_t = all[all.len() - 1];
                if temp <= 0.0 {
                    let pred = sb.pool.step_one(&mut sb.sess, last_t, true)?;
                    out_first = Some(PrefillFirst::Greedy(pred));
                } else {
                    sb.sess.next_tok = last_t;
                    let logits = sb.pool.step_single_logits(&mut sb.sess)?;
                    out_first = Some(PrefillFirst::Logits(logits));
                }
            }
        } else {
            let last_idx = all.len() - 1;
            for (i, &t) in all.iter().enumerate() {
                let is_last = i == last_idx;
                if is_last && logits_end {
                    if temp <= 0.0 {
                        let pred = sb.pool.step_one(&mut sb.sess, t, true)?;
                        out_first = Some(PrefillFirst::Greedy(pred));
                    } else {
                        sb.sess.next_tok = t;
                        let logits = sb.pool.step_single_logits(&mut sb.sess)?;
                        out_first = Some(PrefillFirst::Logits(logits));
                    }
                } else {
                    sb.pool.step_one(&mut sb.sess, t, false)?;
                }
            }
        }
        fg.pos = sb.sess.pos;
        let new_non_pending = all.len().saturating_sub(pending_added);
        if is_sys {
            fg.telemetry.sys_tok += new_non_pending;
        } else {
            fg.telemetry.raw_text_tok += new_non_pending;
        }
        return Ok(out_first);
    }

    let end = fg.pos + all.len();
    if end + 4 >= eng.max_ctx {
        return Err(format!(
            "context window full ({end} / {} tok); run /clear to reset session",
            eng.max_ctx
        ));
    }
    eng.reserve(end + 64, true);
    eng.set_tokens(fg.pos, &all);

    let need_argmax = logits_end && temp <= 0.0;
    if all.len() == 1 {
        // Single-token advance: decode step avoids batch-arena allocation & runs fast matvec kernels.
        eng.step(fg.pos, logits_end, need_argmax)
            .waitUntilCompleted();
    } else {
        eng.ensure_batch(all.len().min(eng.chunk));
        let mut p0 = fg.pos;
        let mut last = None;
        while p0 < end {
            let t = (end - p0).min(eng.chunk);
            let cb = eng.gpu.cmd();
            let at_end = p0 + t == end;
            eng.encode_prefill(
                &cb,
                p0,
                t,
                logits_end && at_end,
                need_argmax && at_end,
            );
            cb.commit();
            last = Some(cb);
            p0 += t;
        }
        if let Some(cb) = last {
            cb.waitUntilCompleted();
        }
    }
    fg.pos = end;
    let new_non_pending = all.len().saturating_sub(pending_added);
    if is_sys {
        fg.telemetry.sys_tok += new_non_pending;
    } else {
        fg.telemetry.raw_text_tok += new_non_pending;
    }
    if logits_end {
        Ok(Some(PrefillFirst::DenseEngine(eng.token_at(end))))
    } else {
        Ok(None)
    }
}

fn ensure_system_initialized(
    eng: &Engine,
    mut sparse: Option<&mut SparseBackend<'_>>,
    mut spec_rt: Option<&mut SpecRuntime>,
    tk: &Tokenizer,
    cfg: &WorkerConfig,
    fg: &mut FgState,
) -> Result<(), String> {
    if fg.initialized {
        return Ok(());
    }
    let sys_text = build_initial_system_text(&cfg.system_prompt, fg.effort, cfg.no_tools);
    let sys_toks = tk.encode(&sys_text, true);

    if let Some(sb) = sparse.as_deref_mut() {
        // Fast batched prefill of initial system prompt on transient `eng` scratch (~150 ms),
        // calibrate `K_DC_MEAN`, load straight into `Kv256kPool`, and immediately shrink `eng`!
        let prev_tail = eng.tail.get();
        eng.tail.set(false);
        eng.reset();
        let chunk_cap = if spec_rt.is_some() { eng.chunk.min(256) } else { eng.chunk };
        eng.reserve(sys_toks.len().max(64) + 64, false);
        eng.ensure_batch(sys_toks.len().min(chunk_cap));
        eng.set_tokens(0, &sys_toks);
        let taps_buf = if spec_rt.is_some() {
            Some(eng.gpu.buffer(4 * chunk_cap * E * 2))
        } else {
            None
        };
        if let Some(sr) = spec_rt.as_deref_mut() {
            sr.dspark.reset();
            sr.sam.add_static_tokens(&sys_toks);
        }
        let mut p0 = 0usize;
        while p0 < sys_toks.len() {
            let t = (sys_toks.len() - p0).min(chunk_cap);
            let cb = eng.gpu.cmd();
            if let Some(ref tb) = taps_buf {
                eng.encode_prefill_with_taps(&cb, p0, t, false, false, Some((tb, t)));
            } else {
                eng.encode_prefill(&cb, p0, t, false, false);
            }
            cb.commit();
            cb.waitUntilCompleted();
            if let (Some(sr), Some(ref tb)) = (spec_rt.as_deref_mut(), &taps_buf) {
                sr.dspark.ingest_context_kv(eng, tb, t, 0, t, p0, false);
            }
            p0 += t;
        }
        eng.release_batch();
        eng.tail.set(prev_tail);

        sb.pool.calibrate_dc_mean_from_engine(sys_toks.len());
        sb.pool
            .load_session_from_engine(&mut sb.sess, sys_toks.len(), 0)?;
        eng.shrink_kv();

        // Pin the head (first 2 pages) and tail (last 2 pages) of the system prompt, capped at half of Top-K.
        let pt = sb.pool.cfg.page_toks;
        let max_pinned = sparse_max_pinned(&sb.pool);
        let head_toks = (2 * pt).min(sys_toks.len());
        sb.sess.pin_pos_range_capped(0, head_toks, pt, max_pinned);
        let tail_start = sys_toks.len().saturating_sub(2 * pt);
        let tail_toks = sys_toks.len().saturating_sub(tail_start);
        sb.sess
            .pin_pos_range_capped(tail_start, tail_toks, pt, max_pinned);

        fg.pos = sb.sess.pos;
        fg.telemetry.sys_tok = sys_toks.len();
        fg.initialized = true;
        return Ok(());
    }

    eng.reset();
    if let Some(sr) = spec_rt.as_deref_mut() {
        sr.dspark.reset();
    }
    let temp = fg.temp;
    fg_prefill(eng, None, spec_rt, fg, &sys_toks, true, false, temp, cfg.top_p)?;
    fg.initialized = true;
    Ok(())
}

/// Mount an `.ikv` cartridge right at `fg.pos` inside an active user/tool message turn.
fn fg_stitch_ikv(
    eng: &Engine,
    mut sparse: Option<&mut SparseBackend<'_>>,
    mut spec_rt: Option<&mut SpecRuntime>,
    fg: &mut FgState,
    ikv_path: &PathBuf,
) -> Result<(usize, f64, u64), String> {
    let p_str = ikv_path.to_string_lossy().to_string();
    let t0 = Instant::now();
    let cart = MountedIkv::open(&p_str)?;
    cart.validate_for_engine(eng)?;
    let n_toks = cart.n_tokens();
    let disk_bytes = cart.file_bytes;
    if let Some(sr) = spec_rt.as_deref_mut() {
        if let Ok(ctoks) = cart.read_all_tokens() {
            sr.sam.add_static_tokens(&ctoks);
        }
        sr.dspark.reset();
    }

    let st = if let Some(sb) = sparse.as_deref_mut() {
        let start_pos = sb.sess.pos;
        let st = stitch_ikv_into_kv256k(eng, &mut sb.pool, &mut sb.sess, &cart)?;
        // Pin tool-message boundary + mounted file header pages so file paths & doc headers stay sharp.
        let pt = sb.pool.cfg.page_toks;
        let max_pinned = sparse_max_pinned(&sb.pool);
        let pin_start = start_pos.saturating_sub(16);
        let pin_len = (start_pos + 128).min(st.end_pos).saturating_sub(pin_start);
        sb.sess
            .pin_pos_range_capped(pin_start, pin_len, pt, max_pinned);
        st
    } else {
        let new_end = fg.pos + n_toks;
        if new_end + 128 >= eng.max_ctx {
            return Err(format!(
                "mounting {} ({n_toks} tok) would exceed ctx {} (current {})",
                cart.header.source_name, eng.max_ctx, fg.pos
            ));
        }
        eng.reserve(new_end + 64, true);
        stitch_mounted_ikvs(eng, &[cart], fg.pos, 0)?
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    fg.pos = st.end_pos;
    fg.telemetry.mounted_ikv_tok += st.mounted_tokens;
    fg.telemetry.mounted_ikv_bytes += disk_bytes;
    fg.telemetry.mounted_stitch_ms_tenths += (elapsed_ms * 10.0).round() as u64;
    Ok((st.mounted_tokens, elapsed_ms, disk_bytes))
}

/// Stitch a sub-cartridge token range `[t_start..t_end)` directly at `fg.pos` in Dense or Sparse.
#[allow(clippy::too_many_arguments)]
fn fg_stitch_ikv_slice(
    eng: &Engine,
    mut sparse: Option<&mut SparseBackend<'_>>,
    mut spec_rt: Option<&mut SpecRuntime>,
    fg: &mut FgState,
    cart: &MountedIkv,
    t_start: usize,
    t_end: usize,
    load_eof_swa_and_cs: bool,
) -> Result<SliceStitchStats, String> {
    if let Some(sr) = spec_rt.as_deref_mut() {
        if let Ok(ctoks) = cart.read_all_tokens() {
            let s = t_start.min(ctoks.len());
            let e = t_end.min(ctoks.len());
            if e > s {
                sr.sam.add_static_tokens(&ctoks[s..e]);
            }
        }
        sr.dspark.reset();
    }
    let st = if let Some(sb) = sparse.as_deref_mut() {
        let start_pos = sb.sess.pos;
        let st = stitch_ikv_slice_kv256k(
            eng,
            &mut sb.pool,
            &mut sb.sess,
            cart,
            t_start,
            t_end,
            load_eof_swa_and_cs,
        )?;
        // Pin first 1–2 pages of each stitched slice so headers/symbols stay sharp in Sparse retrieval.
        let pt = sb.pool.cfg.page_toks;
        let max_pinned = sparse_max_pinned(&sb.pool);
        let pin_start = start_pos.saturating_sub(16);
        let pin_len = (start_pos + 128).min(st.end_pos).saturating_sub(pin_start);
        sb.sess
            .pin_pos_range_capped(pin_start, pin_len, pt, max_pinned);
        st
    } else {
        let len = t_end.saturating_sub(t_start);
        let new_end = fg.pos + len;
        if new_end + 128 >= eng.max_ctx {
            return Err(format!(
                "stitching {} slice ({len} tok) would exceed ctx {} (current {})",
                cart.header.source_name, eng.max_ctx, fg.pos
            ));
        }
        stitch_ikv_slice_dense(eng, cart, fg.pos, t_start, t_end, load_eof_swa_and_cs)?
    };
    fg.pos = st.end_pos;
    fg.telemetry.mounted_ikv_tok += st.stitched_tokens;
    fg.telemetry.mounted_ikv_bytes += st.disk_bytes_read;
    fg.telemetry.mounted_stitch_ms_tenths += (st.stitch_ms * 10.0).round() as u64;
    Ok(st)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecodeMode {
    /// Right after `<|message_model|>`: captures optional native tool name before `<|content_*|>`.
    Header,
    Thinking,
    Text,
    ToolJson,
    ToolText,
}

pub(crate) struct StreamDecoder {
    buf: Vec<u8>,
    mode: DecodeMode,
    header_name: String,
    tool_payload: String,
    tool_progress_marks: usize,
    pub(crate) full_thinking: String,
    pub(crate) full_text: String,
    pub(crate) native_tool_calls: Vec<(String, String)>,
}

impl StreamDecoder {
    pub(crate) fn new() -> Self {
        Self {
            buf: Vec::new(),
            mode: DecodeMode::Header,
            header_name: String::new(),
            tool_payload: String::new(),
            tool_progress_marks: 0,
            full_thinking: String::new(),
            full_text: String::new(),
            native_tool_calls: Vec::new(),
        }
    }

    fn flush_open_tool_call(&mut self) {
        if matches!(self.mode, DecodeMode::ToolJson | DecodeMode::ToolText) {
            let payload = std::mem::take(&mut self.tool_payload);
            let hint = self.header_name.trim().to_string();
            if !payload.trim().is_empty() || !hint.is_empty() {
                self.native_tool_calls.push((hint, payload));
            }
        }
    }

    pub(crate) fn finish(&mut self) {
        self.flush_open_tool_call();
    }

    pub(crate) fn push(&mut self, tk: &Tokenizer, tok: u32) -> (String, String) {
        if tk.is_special(tok) {
            self.buf.clear();
            let raw = tk.decode_bytes(tok);
            let s = String::from_utf8_lossy(&raw);
            match s.as_ref() {
                "<|message_model|>" => {
                    self.flush_open_tool_call();
                    self.mode = DecodeMode::Header;
                    self.header_name.clear();
                    self.tool_payload.clear();
                    self.tool_progress_marks = 0;
                    return (String::new(), String::new());
                }
                "<|content_thinking|>" => {
                    self.mode = DecodeMode::Thinking;
                    self.header_name.clear();
                    return (String::new(), String::new());
                }
                "<|content_text|>" => {
                    self.mode = DecodeMode::Text;
                    self.header_name.clear();
                    return (String::new(), String::new());
                }
                "<|content_invoke_tool_json|>" => {
                    self.mode = DecodeMode::ToolJson;
                    self.tool_payload.clear();
                    self.tool_progress_marks = 0;
                    let label = self.header_name.trim();
                    let note = if label.is_empty() {
                        " [calling tool...]".to_string()
                    } else {
                        format!(" [calling {label}...]")
                    };
                    return (note, String::new());
                }
                "<|content_invoke_tool_text|>" => {
                    self.mode = DecodeMode::ToolText;
                    self.tool_payload.clear();
                    self.tool_progress_marks = 0;
                    let label = self.header_name.trim();
                    let note = if label.is_empty() {
                        " [calling tool...]".to_string()
                    } else {
                        format!(" [calling {label}...]")
                    };
                    return (note, String::new());
                }
                "<|end_message|>" | "<|content_model_end_sampling|>" => {
                    self.flush_open_tool_call();
                    self.mode = DecodeMode::Header;
                    self.header_name.clear();
                    self.tool_payload.clear();
                    self.tool_progress_marks = 0;
                    return (String::new(), String::new());
                }
                _ => return (String::new(), String::new()),
            }
        }
        let bytes = tk.decode_bytes(tok);
        self.buf.extend_from_slice(&bytes);
        let valid = match std::str::from_utf8(&self.buf) {
            Ok(_) => self.buf.len(),
            Err(e) => e.valid_up_to(),
        };
        let emitted = if valid > 0 {
            let s = std::str::from_utf8(&self.buf[..valid])
                .unwrap_or("")
                .to_string();
            self.buf.drain(..valid);
            s
        } else {
            if self.buf.len() > 8 {
                self.buf.clear();
            }
            return (String::new(), String::new());
        };
        match self.mode {
            DecodeMode::Header => {
                self.header_name.push_str(&emitted);
                (String::new(), String::new())
            }
            DecodeMode::Thinking => {
                self.full_thinking.push_str(&emitted);
                (emitted, String::new())
            }
            DecodeMode::Text => {
                self.full_text.push_str(&emitted);
                (String::new(), emitted)
            }
            DecodeMode::ToolJson | DecodeMode::ToolText => {
                self.tool_payload.push_str(&emitted);
                let marks = self.tool_payload.len() / 256;
                if marks > self.tool_progress_marks {
                    self.tool_progress_marks = marks;
                    (".".to_string(), String::new())
                } else {
                    (String::new(), String::new())
                }
            }
        }
    }
}

/// Pipelined dense or `Kv256k-Sparse` decode with live streaming deltas, optional lossless
/// `DSpark + .ikv-SAM` speculative decoding, and per-token `cancel_gen`.
#[allow(clippy::too_many_arguments)]
fn fg_generate(
    eng: &Engine,
    mut sparse: Option<&mut SparseBackend<'_>>,
    mut spec_rt: Option<&mut SpecRuntime>,
    tk: &Tokenizer,
    cfg: &WorkerConfig,
    fg: &mut FgState,
    first: PrefillFirst,
    ttft_ms: f64,
    cancel_gen: &AtomicBool,
    evt_tx: &Sender<WorkerEvent>,
) {
    let _ = evt_tx.send(WorkerEvent::StreamStart);
    cancel_gen.store(false, Ordering::Release);

    let active_max_ctx = sparse
        .as_ref()
        .map(|s| s.pool.cfg.max_ctx)
        .unwrap_or(eng.max_ctx);
    let max_gen = cfg
        .max_new
        .min(active_max_ctx.saturating_sub(fg.pos + 4));
    if max_gen == 0 {
        let _ = evt_tx.send(WorkerEvent::TurnComplete {
            thinking: String::new(),
            text: "(context full; run /clear)".to_string(),
            native_tool_calls: Vec::new(),
            gen_toks: 0,
            gen_tps: 0.0,
            ttft_ms,
            cancelled: false,
            hit_max_new: false,
        });
        return;
    }

    let seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(42)
        ^ (fg.pos as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut sampler = Sampler::new(
        fg.temp,
        crate::harness::INKLING_DEFAULT_TOP_K,
        cfg.top_p,
        eng.softcap,
        seed,
    );
    let eos = tk.eos;
    let mut dec = StreamDecoder::new();

    if sparse.is_none() && spec_rt.is_none() {
        eng.release_batch();
    }
    let t0 = Instant::now();
    let mut tok = match first {
        PrefillFirst::Greedy(t) => t,
        PrefillFirst::Logits(lg) => sampler.sample_with_softcap(&lg, eng.effective_decode_softcap()),
        PrefillFirst::DenseEngine(g) => {
            if sampler.greedy() {
                g
            } else {
                sampler.sample(eng.logits())
            }
        }
    };
    let mut n = 1usize;
    let mut cancelled = cancel_gen.load(Ordering::Acquire);

    let emit_tok = |t: u32, dec: &mut StreamDecoder| {
        if t == eos {
            return;
        }
        let (dt, dx) = dec.push(tk, t);
        if !dt.is_empty() || !dx.is_empty() {
            let _ = evt_tx.send(WorkerEvent::StreamDelta {
                thinking: dt,
                text: dx,
            });
        }
    };

    if let Some(sr) = spec_rt.as_deref_mut() {
        let mut rng = seed;
        let mut was_cancelled = cancelled;
        let on_tok = |t: u32| -> bool {
            if cancel_gen.load(Ordering::Acquire) {
                was_cancelled = true;
                return false;
            }
            if t != eos {
                emit_tok(t, &mut dec);
            }
            t != eos
        };
        let res = if let Some(sb) = sparse.as_deref_mut() {
            sb.pool.verify_moe = sr.verify_moe;
            sr.enter_decode(eng);
            let r = if sr.use_tree4 {
                let tr4 = TreeSpec::width2_t4();
                dspark::generate_spec_sparse_tree(
                    &mut sb.pool,
                    &mut sb.sess,
                    &mut sr.dspark,
                    Some(&mut sr.sam),
                    tok,
                    max_gen,
                    &tr4,
                    fg.temp,
                    cfg.top_p,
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
                    fg.temp,
                    cfg.top_p,
                    crate::harness::INKLING_DEFAULT_TOP_K,
                    &mut rng,
                    on_tok,
                )
            };
            sb.pool.verify_moe = VerifyMoeOpt::exact();
            sr.leave_decode(eng);
            r
        } else {
            eng.verify_moe.set(sr.verify_moe);
            sr.enter_decode(eng);
            let r = Ok(dspark::generate_spec_dense(
                eng,
                &mut sr.dspark,
                Some(&mut sr.sam),
                fg.pos,
                tok,
                max_gen,
                sr.spec_k,
                fg.temp,
                cfg.top_p,
                crate::harness::INKLING_DEFAULT_TOP_K,
                &mut rng,
                on_tok,
            ));
            eng.verify_moe.set(VerifyMoeOpt::exact());
            sr.leave_decode(eng);
            r
        };
        match res {
            Ok((gen, st)) => {
                fg.pos = st.end_pos;
                fg.pending = st.pending_tok;
                n = gen.len();
                tok = gen.last().copied().unwrap_or(tok);
                cancelled = was_cancelled;
            }
            Err(e) => {
                let _ = evt_tx.send(WorkerEvent::Error(format!("spec decode error: {e}")));
                fg.pending = Some(tok);
            }
        }
    } else {
    if tok != eos && !cancelled {
        emit_tok(tok, &mut dec);
    }

    let ctx_left = |pos: usize| active_max_ctx.saturating_sub(pos + 1);
    let mut stop = tok == eos || cancelled || n >= max_gen || ctx_left(fg.pos) < 3;

    if let Some(sb) = sparse.as_deref_mut() {
        while !stop {
            let next_res = if sampler.greedy() {
                sb.pool.step_one(&mut sb.sess, tok, true)
            } else {
                sb.sess.next_tok = tok;
                sb.pool
                    .step_single_logits(&mut sb.sess)
                    .map(|lg| sampler.sample_with_softcap(&lg, eng.effective_decode_softcap()))
            };
            match next_res {
                Ok(next_tok) => {
                    fg.pos = sb.sess.pos;
                    tok = next_tok;
                    n += 1;
                    cancelled = cancel_gen.load(Ordering::Acquire);
                    if tok != eos && !cancelled {
                        emit_tok(tok, &mut dec);
                    }
                    stop = tok == eos || cancelled || n >= max_gen || ctx_left(fg.pos) < 3;
                }
                Err(e) => {
                    let _ = evt_tx.send(WorkerEvent::Error(format!("Kv256k step error: {e}")));
                    break;
                }
            }
        }
        fg.pending = Some(tok);
    } else if sampler.greedy() {
        if stop {
            fg.pending = Some(tok);
        } else {
            eng.set_tokens(fg.pos, &[tok]);
            let mut inflight: VecDeque<(usize, _)> = VecDeque::new();
            eng.gen_reserve(fg.pos);
            inflight.push_back((fg.pos, eng.step(fg.pos, true, true)));
            loop {
                if inflight.len() < 2 {
                    let pos = inflight.back().unwrap().0 + 1;
                    if pos >= eng.gen_capacity() {
                        for (_, cb) in inflight.iter() {
                            cb.waitUntilCompleted();
                        }
                        eng.gen_reserve(pos);
                    }
                    inflight.push_back((pos, eng.step(pos, true, true)));
                }
                let (pos, cb) = inflight.pop_front().unwrap();
                cb.waitUntilCompleted();
                fg.pos = pos + 1;
                tok = eng.token_at(pos + 1);
                n += 1;
                cancelled = cancel_gen.load(Ordering::Acquire);
                if tok != eos && !cancelled {
                    emit_tok(tok, &mut dec);
                }
                stop = tok == eos || cancelled || n >= max_gen || ctx_left(fg.pos) < 3;
                if stop {
                    match inflight.pop_front() {
                        Some((p2, cb2)) => {
                            cb2.waitUntilCompleted();
                            fg.pos = p2 + 1;
                            fg.pending = None;
                        }
                        None => {
                            fg.pending = Some(tok);
                        }
                    }
                    break;
                }
            }
        }
    } else {
        while !stop {
            eng.set_tokens(fg.pos, &[tok]);
            eng.gen_reserve(fg.pos);
            eng.step(fg.pos, true, false).waitUntilCompleted();
            fg.pos += 1;
            tok = sampler.sample_with_softcap(eng.logits(), eng.effective_decode_softcap());
            n += 1;
            cancelled = cancel_gen.load(Ordering::Acquire);
            if tok != eos && !cancelled {
                emit_tok(tok, &mut dec);
            }
            stop = tok == eos || cancelled || n >= max_gen || ctx_left(fg.pos) < 2;
        }
        fg.pending = Some(tok);
    }
    }

    dec.finish();
    let hit_max_new = !cancelled && tok != eos && n >= max_gen;
    fg.needs_close_model = tok != eos;
    fg.telemetry.generated_tok += n;
    let gen_secs = t0.elapsed().as_secs_f64().max(1e-9);
    let gen_tps = n as f64 / gen_secs;
    let _ = evt_tx.send(WorkerEvent::Telemetry(fg.telemetry.clone()));
    let _ = evt_tx.send(WorkerEvent::TurnComplete {
        thinking: dec.full_thinking.trim().to_string(),
        text: dec.full_text.trim().to_string(),
        native_tool_calls: dec.native_tool_calls,
        gen_toks: n,
        gen_tps,
        ttft_ms,
        cancelled,
        hit_max_new,
    });
}

// =============================================================================
// Worker Main Loop (Cooperative Foreground Priority 1 + Idle Shadow Priority 2)
// =============================================================================

/// Safe cap on pinned pages per session so structural pins never consume more than half of Top-K.
#[inline]
pub(crate) fn sparse_max_pinned(pool: &Kv256kPool<'_>) -> usize {
    (pool.cfg.top_k_pages / 2).max(4)
}

pub(crate) fn init_sparse_backend<'a>(
    eng: &'a Engine,
    cfg: &WorkerConfig,
) -> Result<(SparseBackend<'a>, usize, String), String> {
    init_sparse_backend_slots(eng, cfg, 1)
}

/// `slots`: how many sessions the pool can hold at once (the server keeps a checkpoint of the conversation
/// beside the session that generates: 2).
pub(crate) fn init_sparse_backend_slots<'a>(
    eng: &'a Engine,
    cfg: &WorkerConfig,
    slots: usize,
) -> Result<(SparseBackend<'a>, usize, String), String> {
    if !eng.hgemm {
        return Err("Kv256k-Sparse requires the validated fp16 tensor path".to_string());
    }
    let sparse_ctx = resolve_sparse_ctx(cfg.ctx, cfg.ctx_set, cfg.sparse);
    let pt = resolve_sparse_page_toks(sparse_ctx);
    let sparse_bits = if cfg.pool_bits == 3 { 3u32 } else { 4u32 };
    let top_k = resolve_sparse_top_k(cfg.top_k_pages, pt);
    let n_pages = sparse_ctx.div_ceil(pt) + 8;
    let hot_pages = sparse_hot_pages(n_pages);
    let comp_pb = Kv256kPool::full_comp_page_bytes(pt, sparse_bits);
    let sum_pb = Kv256kPool::summary_page_bytes_for(true);
    let _ = (comp_pb, sum_pb);
    let max_mem_bytes = sparse_pool_max_mem(sparse_ctx, cfg.pool_bits);
    let pool_cfg = Kv256kConfig {
        max_active_batch: slots.max(1),
        max_ctx: sparse_ctx,
        page_toks: pt,
        kv_bits: sparse_bits,
        top_k_pages: top_k,
        use_centroids: true,
        use_wht2_sketch: true,
        use_tiered_swa: true,
        swa_inner_fp16: false,
        use_dc_mean: true,
        duo: DuoHeadConfig::all_retrieval(),
        max_mem_bytes,
        sum_pool_pages: n_pages,
        hot_full_pages: hot_pages,
        chunk_cap: 256,
    };
    let pool = Kv256kPool::try_new(eng, pool_cfg)?;
    let bits_tag = if sparse_bits == 4 { "KV4" } else { "K3V2" };
    let lbl = format!(
        "SPARSE {} ({bits_tag}·P{pt}·TopK={top_k})",
        fmt_tok_compact(sparse_ctx)
    );
    Ok((
        SparseBackend {
            pool,
            sess: Kv256kSession::new(0),
        },
        sparse_ctx,
        lbl,
    ))
}

fn run_worker_thread(
    cfg: WorkerConfig,
    shadow: Arc<Mutex<ShadowStore>>,
    cmd_rx: Receiver<WorkerCmd>,
    evt_tx: Sender<WorkerEvent>,
    fg_urgent: Arc<AtomicBool>,
    cancel_gen: Arc<AtomicBool>,
) {
    if !std::path::Path::new(&cfg.model).is_file() {
        let _ = evt_tx.send(WorkerEvent::InitError(format!(
            "model file not found: {}",
            cfg.model
        )));
        return;
    }

    let eng_ctx = resolve_engine_ctx(cfg.ctx, cfg.sparse);
    if cfg.sparse { set_sparse_reserve(resolve_sparse_ctx(cfg.ctx, cfg.ctx_set, cfg.sparse), cfg.pool_bits); }
    let eng = Engine::load(&cfg.model, eng_ctx);
    eng.set_loopcd(cfg.loopcd);
    let tk = Tokenizer::load(&eng.g);
    let tc_tag = apply_think_compress(
        &eng,
        &tk,
        cfg.think_compress,
        cfg.think_compress_dir.as_deref(),
        cfg.think_compress_coda,
    );
    let kv_format = kv_bits_to_format(cfg.kv_bits);

    let (mut sparse, active_max_ctx, mut kv_mode_label) = if cfg.sparse {
        match init_sparse_backend(&eng, &cfg) {
            Ok((sb, ctx, lbl)) => (Some(sb), ctx, lbl),
            Err(e) => {
                eprintln!("[harness] Kv256k-Sparse init failed ({e}); falling back to Dense FP16");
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

    let mut spec_rt = if let Some(ref ds_path) = cfg.dspark_path {
        match SpecRuntime::load(
            &eng,
            ds_path,
            active_max_ctx,
            cfg.spec_k,
            &cfg.turbo,
            cfg.ws_patch.as_deref(),
            cfg.n_pass,
            cfg.think_exp_bias,
            cfg.think_exp_bias_path.as_deref(),
        ) {
            Ok(sr) => {
                kv_mode_label.push('+');
                kv_mode_label.push_str(&sr.label);
                Some(sr)
            }
            Err(e) => {
                eprintln!("[harness] DSpark init failed ({e}); continuing without speculative decoding");
                None
            }
        }
    } else {
        None
    };
    if let Some(ref tag) = tc_tag {
        kv_mode_label.push('+');
        kv_mode_label.push_str(tag);
    }
    if cfg.loopcd.is_enabled() {
        kv_mode_label.push('+');
        kv_mode_label.push_str(&cfg.loopcd.tag());
    }

    let mut fg = FgState::new(active_max_ctx, cfg.effort, cfg.temp);
    let _ = evt_tx.send(WorkerEvent::Ready {
        vocab: eng.n_vocab,
        max_ctx: active_max_ctx,
        kv_mode_label,
    });
    let _ = evt_tx.send(WorkerEvent::Telemetry(fg.telemetry.clone()));

    let shadow_disabled = cfg.no_shadow || cfg.no_ikv;
    let mut last_status = if shadow_disabled {
        ShadowWorkerStatus::Disabled
    } else {
        ShadowWorkerStatus::Idle
    };
    let _ = evt_tx.send(WorkerEvent::ShadowStatus(last_status.clone()));

    let mut emit_status = |st: ShadowWorkerStatus| {
        if st != last_status {
            last_status = st.clone();
            let _ = evt_tx.send(WorkerEvent::ShadowStatus(st));
        }
    };

    let mut force_pack_burst = false;
    let mut pending_cmd: Option<WorkerCmd> = None;

    loop {
        // ---------------------------------------------------------------------
        // Priority 1: Drain foreground commands immediately!
        // ---------------------------------------------------------------------
        let mut handled_cmd = false;
        while let Some(cmd) = pending_cmd.take().or_else(|| cmd_rx.try_recv().ok()) {
            handled_cmd = true;
            match cmd {
                WorkerCmd::Shutdown => {
                    fg.backup = None;
                    return;
                }
                WorkerCmd::PackNow => {
                    if shadow_disabled {
                        let msg = if cfg.no_ikv {
                            ".ikv caching disabled (--no-ikv)".to_string()
                        } else {
                            "shadow compiler disabled (--no-shadow)".to_string()
                        };
                        let _ = evt_tx.send(WorkerEvent::Info(msg));
                    } else {
                        if let Ok(mut st) = shadow.lock() {
                            st.enqueue_all_pending(true);
                        }
                        force_pack_burst = true;
                        let _ = evt_tx.send(WorkerEvent::Info(
                            "queued all pending workspace files for shadow .ikv compilation"
                                .to_string(),
                        ));
                    }
                }
                WorkerCmd::SetEffort(new_eff) => {
                    fg.effort = new_eff.clamp(0.0, 1.0);
                    if fg.initialized {
                        if sparse.is_none() {
                            fg.ensure_restored(&eng);
                        }
                        let eff_s = format_effort(fg.effort);
                        let msg = format!(
                            "<|message_system|><|content_text|>Thinking effort level: {eff_s}<|end_message|>"
                        );
                        let mut toks = Vec::new();
                        if fg.needs_close_model {
                            toks.extend(tk.encode("<|end_message|><|content_model_end_sampling|>", true));
                            fg.needs_close_model = false;
                        }
                        toks.extend(tk.encode(&msg, true));
                        let temp = fg.temp;
                        if let Err(e) =
                            fg_prefill(&eng, sparse.as_mut(), spec_rt.as_mut(), &mut fg, &toks, true, false, temp, cfg.top_p)
                        {
                            let _ = evt_tx.send(WorkerEvent::Error(e));
                        } else {
                            let _ = evt_tx.send(WorkerEvent::Telemetry(fg.telemetry.clone()));
                        }
                    }
                    let _ = evt_tx.send(WorkerEvent::Info(format!(
                        "thinking effort set to {}",
                        format_effort(fg.effort)
                    )));
                }
                WorkerCmd::SetTemp(new_temp) => {
                    fg.temp = new_temp.max(0.0);
                    let desc = if fg.temp <= 0.0 {
                        "greedy (temp=0)".to_string()
                    } else {
                        format!(
                            "temp={:.2} (top_p={:.2}, top_k={})",
                            fg.temp,
                            cfg.top_p,
                            crate::harness::INKLING_DEFAULT_TOP_K
                        )
                    };
                    let _ = evt_tx.send(WorkerEvent::Info(format!("sampling set to {desc}")));
                }
                WorkerCmd::SetBackend(want_sparse_opt) => {
                    let want_sparse = want_sparse_opt.unwrap_or(sparse.is_none());
                    if want_sparse == sparse.is_some() {
                        let cur = if sparse.is_some() {
                            "Kv256k-Sparse"
                        } else {
                            "Dense FP16"
                        };
                        let _ = evt_tx.send(WorkerEvent::Info(format!(
                            "already using {cur} KV backend"
                        )));
                    } else if want_sparse {
                        fg.clear(&eng);
                        if let Some(sr) = spec_rt.as_mut() { sr.reset(); }
                        eng.shrink_kv();
                        match init_sparse_backend(&eng, &cfg) {
                            Ok((sb, new_ctx, mut lbl)) => {
                                if spec_rt.is_some() { lbl.push_str("+DSpark"); }
                                sparse = Some(sb);
                                fg.telemetry = TokenTelemetry::new(new_ctx);
                                let _ = evt_tx.send(WorkerEvent::BackendChanged {
                                    max_ctx: new_ctx,
                                    kv_mode_label: lbl.clone(),
                                });
                                let _ = evt_tx.send(WorkerEvent::Telemetry(fg.telemetry.clone()));
                                let _ = evt_tx.send(WorkerEvent::Info(format!(
                                    "switched KV backend -> {lbl} (session context reset)"
                                )));
                            }
                            Err(e) => {
                                let _ = evt_tx.send(WorkerEvent::Error(format!(
                                    "failed to enable Kv256k-Sparse: {e}"
                                )));
                            }
                        }
                    } else {
                        if let Some(mut sb) = sparse.take() {
                            sb.pool.reset_session(&mut sb.sess);
                        }
                        fg.clear(&eng);
                        if let Some(sr) = spec_rt.as_mut() { sr.reset(); }
                        let new_ctx = eng.max_ctx;
                        let mut lbl = format!("DENSE {}", fmt_tok_compact(new_ctx));
                        if spec_rt.is_some() { lbl.push_str("+DSpark"); }
                        fg.telemetry = TokenTelemetry::new(new_ctx);
                        let _ = evt_tx.send(WorkerEvent::BackendChanged {
                            max_ctx: new_ctx,
                            kv_mode_label: lbl.clone(),
                        });
                        let _ = evt_tx.send(WorkerEvent::Telemetry(fg.telemetry.clone()));
                        let _ = evt_tx.send(WorkerEvent::Info(format!(
                            "switched KV backend -> {lbl} (Kv256k pool freed; session context reset)"
                        )));
                    }
                }
                WorkerCmd::ClearSession => {
                    if let Some(sb) = sparse.as_mut() {
                        sb.pool.reset_session(&mut sb.sess);
                        sb.pool.clear_dc_mean();
                    }
                    fg.clear(&eng);
                    if let Some(sr) = spec_rt.as_mut() { sr.reset(); }
                    let _ = evt_tx.send(WorkerEvent::Telemetry(fg.telemetry.clone()));
                    let _ = evt_tx.send(WorkerEvent::Info("session context cleared".to_string()));
                }
                WorkerCmd::MountFile {
                    rel_path,
                    abs_path,
                    ikv_path,
                } => {
                    if cfg.no_ikv {
                        let _ = evt_tx.send(WorkerEvent::Error(
                            ".ikv mounting is disabled in --no-ikv mode".to_string(),
                        ));
                        continue;
                    }
                    emit_status(ShadowWorkerStatus::PausedGpuActive);
                    if sparse.is_none() {
                        fg.ensure_restored(&eng);
                    }

                    // If not yet compiled, compile into `.shadow-ikv/` first (preserving fg KV!).
                    let ready_ikv: Result<PathBuf, String> = if let Some(p) = ikv_path {
                        Ok(p)
                    } else {
                        compile_single_file_foreground(
                            &eng,
                            sparse.is_some(),
                            &tk,
                            &mut fg,
                            &shadow,
                            &rel_path,
                            &abs_path,
                            kv_format,
                            &evt_tx,
                        )
                    };

                    match ready_ikv {
                        Ok(cart_path) => {
                            if let Err(e) =
                                ensure_system_initialized(&eng, sparse.as_mut(), spec_rt.as_mut(), &tk, &cfg, &mut fg)
                            {
                                let _ = evt_tx.send(WorkerEvent::Error(e));
                            } else {
                                let mut open = Vec::new();
                                if fg.needs_close_model {
                                    open.extend(tk.encode("<|end_message|><|content_model_end_sampling|>", true));
                                    fg.needs_close_model = false;
                                }
                                open.extend(tk.encode(
                                    &format!(
                                        "<|message_user|><|content_text|>Mounted reference file `{rel_path}`:\n"
                                    ),
                                    true,
                                ));
                                let close = tk.encode("\n<|end_message|>", true);
                                let temp = fg.temp;
                                if let Err(e) = fg_prefill(
                                    &eng,
                                    sparse.as_mut(),
                                    spec_rt.as_mut(),
                                    &mut fg,
                                    &open,
                                    false,
                                    false,
                                    temp,
                                    cfg.top_p,
                                ) {
                                    let _ = evt_tx.send(WorkerEvent::Error(e));
                                } else {
                                    match fg_stitch_ikv(&eng, sparse.as_mut(), spec_rt.as_mut(), &mut fg, &cart_path) {
                                        Ok((toks, ms, bytes)) => {
                                            let _ = fg_prefill(
                                                &eng,
                                                sparse.as_mut(),
                                                spec_rt.as_mut(),
                                                &mut fg,
                                                &close,
                                                false,
                                                false,
                                                temp,
                                                cfg.top_p,
                                            );
                                            let _ = evt_tx
                                                .send(WorkerEvent::Telemetry(fg.telemetry.clone()));
                                            let _ = evt_tx.send(WorkerEvent::IkvMounted {
                                                rel_path,
                                                tokens: toks,
                                                stitch_ms: ms,
                                                disk_bytes: bytes,
                                                from_tool: false,
                                            });
                                        }
                                        Err(e) => {
                                            let _ = evt_tx.send(WorkerEvent::Error(e));
                                        }
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            let _ = evt_tx.send(WorkerEvent::Error(e));
                        }
                    }
                }
                WorkerCmd::UserMessage { text } => {
                    emit_status(ShadowWorkerStatus::PausedGpuActive);
                    if sparse.is_none() {
                        fg.ensure_restored(&eng);
                    }
                    let t_turn = Instant::now();
                    if let Err(e) =
                        ensure_system_initialized(&eng, sparse.as_mut(), spec_rt.as_mut(), &tk, &cfg, &mut fg)
                    {
                        let _ = evt_tx.send(WorkerEvent::Error(e));
                        continue;
                    }
                    let u_str = format!("<|message_user|><|content_text|>{text}<|end_message|>");
                    let mut u_toks = Vec::new();
                    if fg.needs_close_model {
                        u_toks.extend(tk.encode("<|end_message|><|content_model_end_sampling|>", true));
                        fg.needs_close_model = false;
                    }
                    let user_start = fg.pos + usize::from(fg.pending.is_some());
                    u_toks.extend(tk.encode(&u_str, true));
                    let temp = fg.temp;
                    match fg_prefill(&eng, sparse.as_mut(), spec_rt.as_mut(), &mut fg, &u_toks, false, true, temp, cfg.top_p)
                    {
                        Ok(Some(first)) => {
                            if !fg.pinned_first_user {
                                if let Some(sb) = sparse.as_mut() {
                                    let pt = sb.pool.cfg.page_toks;
                                    let max_pinned = sparse_max_pinned(&sb.pool);
                                    let pin_len = (2 * pt).min(u_toks.len());
                                    sb.sess
                                        .pin_pos_range_capped(user_start, pin_len, pt, max_pinned);
                                }
                                fg.pinned_first_user = true;
                            }
                            let ttft_ms = t_turn.elapsed().as_secs_f64() * 1e3;
                            let _ = evt_tx.send(WorkerEvent::Telemetry(fg.telemetry.clone()));
                            fg_generate(
                                &eng,
                                sparse.as_mut(),
                                spec_rt.as_mut(),
                                &tk,
                                &cfg,
                                &mut fg,
                                first,
                                ttft_ms,
                                &cancel_gen,
                                &evt_tx,
                            );
                        }
                        Ok(None) => {}
                        Err(e) => {
                            let _ = evt_tx.send(WorkerEvent::Error(e));
                        }
                    }
                }
                WorkerCmd::ToolResultsBatch { items } => {
                    emit_status(ShadowWorkerStatus::PausedGpuActive);
                    if sparse.is_none() {
                        fg.ensure_restored(&eng);
                    }
                    let t_turn = Instant::now();
                    if let Err(e) =
                        ensure_system_initialized(&eng, sparse.as_mut(), spec_rt.as_mut(), &tk, &cfg, &mut fg)
                    {
                        let _ = evt_tx.send(WorkerEvent::Error(e));
                        continue;
                    }

                    // Emit Inkling-native `<|message_tool|>{fn}<|content_text|>{body}<|end_message|>`
                    // messages, coalesced into one prefill pass (only splitting around live `.ikv`
                    // stitches!).
                    let mut pending_toks: Vec<u32> = Vec::new();
                    if fg.needs_close_model {
                        pending_toks.extend(
                            tk.encode("<|end_message|><|content_model_end_sampling|>", true),
                        );
                        fg.needs_close_model = false;
                    }

                    let mut failed = false;
                    for item in items {
                        match item {
                            ToolResultItem::Text { tool, target: _, body } => {
                                let content_tok = if tool == "parse_error" {
                                    "<|content_tool_error|>"
                                } else {
                                    "<|content_text|>"
                                };
                                let head = format!("<|message_tool|>{tool}{content_tok}");
                                pending_toks.extend(tk.encode(&head, true));
                                pending_toks.extend(tk.encode(&body, false));
                                pending_toks.extend(tk.encode("<|end_message|>", true));
                            }
                            ToolResultItem::MountIkv {
                                tool,
                                rel_path,
                                ikv_path,
                            } => {
                                let head = format!("<|message_tool|>{tool}<|content_text|>");
                                pending_toks.extend(tk.encode(&head, true));
                                let temp = fg.temp;
                                if let Err(e) = fg_prefill(
                                    &eng,
                                    sparse.as_mut(),
                                    spec_rt.as_mut(),
                                    &mut fg,
                                    &pending_toks,
                                    false,
                                    false,
                                    temp,
                                    cfg.top_p,
                                ) {
                                    let _ = evt_tx.send(WorkerEvent::Error(e));
                                    failed = true;
                                    break;
                                }
                                pending_toks.clear();

                                match fg_stitch_ikv(&eng, sparse.as_mut(), spec_rt.as_mut(), &mut fg, &ikv_path) {
                                    Ok((toks, ms, bytes)) => {
                                        let _ = evt_tx.send(WorkerEvent::IkvMounted {
                                            rel_path: rel_path.clone(),
                                            tokens: toks,
                                            stitch_ms: ms,
                                            disk_bytes: bytes,
                                            from_tool: true,
                                        });
                                    }
                                    Err(e) => {
                                        let fallback = format!("(mount error: {e})");
                                        pending_toks.extend(tk.encode(&fallback, false));
                                    }
                                }
                                pending_toks.extend(tk.encode("<|end_message|>", true));
                            }
                            ToolResultItem::MountIkvChain { tool, segments } => {
                                let head = format!("<|message_tool|>{tool}<|content_text|>");
                                pending_toks.extend(tk.encode(&head, true));

                                enum PlannedSeg {
                                    RawToks(Vec<u32>),
                                    MappedSlice {
                                        cart: MountedIkv,
                                        tokens: Vec<u32>,
                                        label: String,
                                        t_start: usize,
                                        t_end: usize,
                                        lead_toks: Vec<u32>,
                                        trail_toks: Vec<u32>,
                                        at_file_eof: bool,
                                        file_ends_with_nl: bool,
                                    },
                                }

                                // 1. Pre-plan every segment (exact byte->token verification before touching KV)
                                let mut planned: Vec<PlannedSeg> = Vec::with_capacity(segments.len());
                                for seg in segments {
                                    match seg {
                                        IkvChainSegment::Literal(lit) => {
                                            planned.push(PlannedSeg::RawToks(tk.encode(&lit, false)));
                                        }
                                        IkvChainSegment::Slice {
                                            rel_path,
                                            ikv_path,
                                            byte_start,
                                            byte_end,
                                            file_len,
                                            file_ends_with_nl,
                                            label,
                                            raw_fallback,
                                        } => {
                                            let p_str = ikv_path.to_string_lossy().to_string();
                                            let mapped_ok = (|| -> Option<PlannedSeg> {
                                                let cart = MountedIkv::open(&p_str).ok()?;
                                                cart.validate_for_engine(&eng).ok()?;
                                                let tokens = cart.read_all_tokens().ok()?;
                                                let hdr_len =
                                                    format!("// === FILE: {rel_path} ===\n").len();
                                                let m = map_byte_span_to_tokens(
                                                    &tokens,
                                                    hdr_len + byte_start,
                                                    hdr_len + byte_end,
                                                    &raw_fallback,
                                                    |t| tk.decode_bytes(t),
                                                )?;
                                                if m.t_end <= m.t_start {
                                                    return None;
                                                }
                                                let lead_toks = if m.lead_text.is_empty() {
                                                    Vec::new()
                                                } else {
                                                    tk.encode(&m.lead_text, false)
                                                };
                                                let trail_toks = if m.trail_text.is_empty() {
                                                    Vec::new()
                                                } else {
                                                    tk.encode(&m.trail_text, false)
                                                };
                                                Some(PlannedSeg::MappedSlice {
                                                    cart,
                                                    tokens,
                                                    label,
                                                    t_start: m.t_start,
                                                    t_end: m.t_end,
                                                    lead_toks,
                                                    trail_toks,
                                                    at_file_eof: byte_end == file_len,
                                                    file_ends_with_nl,
                                                })
                                            })();
                                            match mapped_ok {
                                                Some(ps) => planned.push(ps),
                                                None => planned.push(PlannedSeg::RawToks(
                                                    tk.encode(&raw_fallback, false),
                                                )),
                                            }
                                        }
                                    }
                                }

                                // 2. Compute suffix token counts so earlier slices know whether >= EXT tokens follow
                                let n_segs = planned.len();
                                let seg_lens: Vec<usize> = planned
                                    .iter()
                                    .map(|p| match p {
                                        PlannedSeg::RawToks(v) => v.len(),
                                        PlannedSeg::MappedSlice {
                                            t_start,
                                            t_end,
                                            lead_toks,
                                            trail_toks,
                                            ..
                                        } => lead_toks.len() + (t_end - t_start) + trail_toks.len(),
                                    })
                                    .collect();
                                let mut after_toks = vec![0usize; n_segs];
                                let mut running_after = 0usize;
                                for idx in (0..n_segs).rev() {
                                    after_toks[idx] = running_after;
                                    running_after += seg_lens[idx];
                                }

                                // 3. Execute ordered hybrid stitch / prefill chain
                                for (idx, seg) in planned.into_iter().enumerate() {
                                    match seg {
                                        PlannedSeg::RawToks(toks) => {
                                            pending_toks.extend(toks);
                                        }
                                        PlannedSeg::MappedSlice {
                                            cart,
                                            tokens,
                                            label,
                                            t_start,
                                            mut t_end,
                                            lead_toks,
                                            mut trail_toks,
                                            at_file_eof,
                                            file_ends_with_nl,
                                        } => {
                                            let is_last_seg = idx + 1 == n_segs;
                                            // `format_file_document` appends one extra '\n' at EOF.
                                            // When slicing through exact EOF, absorb that 1-token '\n'
                                            // so `cat` / `tail` / `sed -n 'A,$p'` hit Case 2 (0-prefill)!
                                            if at_file_eof
                                                && t_end < cart.n_tokens()
                                                && cart.n_tokens() - t_end <= 2
                                                && (is_last_seg || file_ends_with_nl)
                                            {
                                                let rem_all_nl = tokens[t_end..cart.n_tokens()]
                                                    .iter()
                                                    .all(|&t| {
                                                        tk.decode_bytes(t)
                                                            .iter()
                                                            .all(|&b| b == b'\n')
                                                    });
                                                let trail_all_nl = trail_toks.iter().all(|&t| {
                                                    tk.decode_bytes(t)
                                                        .iter()
                                                        .all(|&b| b == b'\n')
                                                });
                                                if rem_all_nl && trail_all_nl {
                                                    t_end = cart.n_tokens();
                                                    trail_toks.clear();
                                                }
                                            }

                                            let s_len = t_end - t_start;
                                            let following = trail_toks.len() + after_toks[idx];
                                            let need_tail = EXT.saturating_sub(following);

                                            // Determine stitching plan: Some((stitch_end, load_eof_swa_cs))
                                            let plan: Option<(usize, bool)> = if t_start == 0
                                                && t_end == cart.n_tokens()
                                                && lead_toks.is_empty()
                                                && trail_toks.is_empty()
                                            {
                                                // Case 1: Whole file
                                                Some((t_end, true))
                                            } else if t_end == cart.n_tokens() && s_len >= EXT {
                                                // Case 2: EOF tail >= EXT (0 tokens prefilled!)
                                                Some((t_end, true))
                                            } else if following >= EXT && s_len >= 128 {
                                                // Case 3: Earlier chained slice with >= EXT tokens following (100% stitched!)
                                                Some((t_end, false))
                                            } else if s_len > need_tail + 128 {
                                                // Case 4: Hybrid mid-file slice (stitch prefix, prefill last `need_tail` tokens!)
                                                Some((t_end - need_tail, false))
                                            } else {
                                                // Case 5: Short slice -> exact raw prefill fallback
                                                None
                                            };

                                            if let Some((stitch_end, load_eof)) = plan {
                                                pending_toks.extend_from_slice(&lead_toks);
                                                if !pending_toks.is_empty() || fg.pending.is_some()
                                                {
                                                    let temp = fg.temp;
                                                    if let Err(e) = fg_prefill(
                                                        &eng,
                                                        sparse.as_mut(),
                                                        spec_rt.as_mut(),
                                                        &mut fg,
                                                        &pending_toks,
                                                        false,
                                                        false,
                                                        temp,
                                                        cfg.top_p,
                                                    ) {
                                                        let _ = evt_tx.send(WorkerEvent::Error(e));
                                                        failed = true;
                                                        break;
                                                    }
                                                    pending_toks.clear();
                                                }

                                                match fg_stitch_ikv_slice(
                                                    &eng,
                                                    sparse.as_mut(),
                                                    spec_rt.as_mut(),
                                                    &mut fg,
                                                    &cart,
                                                    t_start,
                                                    stitch_end,
                                                    load_eof,
                                                ) {
                                                    Ok(st) => {
                                                        let _ = evt_tx.send(
                                                            WorkerEvent::IkvMounted {
                                                                rel_path: label,
                                                                tokens: st.stitched_tokens,
                                                                stitch_ms: st.stitch_ms,
                                                                disk_bytes: st.disk_bytes_read,
                                                                from_tool: true,
                                                            },
                                                        );
                                                        if stitch_end < t_end {
                                                            pending_toks.extend_from_slice(
                                                                &tokens[stitch_end..t_end],
                                                            );
                                                        }
                                                        pending_toks.extend_from_slice(&trail_toks);
                                                    }
                                                    Err(e) => {
                                                        if e.contains("exceed")
                                                            || e.contains("context window full")
                                                        {
                                                            let _ =
                                                                evt_tx.send(WorkerEvent::Error(e));
                                                            failed = true;
                                                            break;
                                                        }
                                                        // Graceful fallback to exact raw tokens on transient I/O error
                                                        pending_toks.extend_from_slice(
                                                            &tokens[t_start..t_end],
                                                        );
                                                        pending_toks.extend_from_slice(&trail_toks);
                                                    }
                                                }
                                            } else {
                                                pending_toks.extend_from_slice(&lead_toks);
                                                pending_toks
                                                    .extend_from_slice(&tokens[t_start..t_end]);
                                                pending_toks.extend_from_slice(&trail_toks);
                                            }
                                        }
                                    }
                                }
                                if failed {
                                    break;
                                }
                                pending_toks.extend(tk.encode("<|end_message|>", true));
                            }
                        }
                    }
                    if failed {
                        continue;
                    }

                    let temp = fg.temp;
                    match fg_prefill(
                        &eng,
                        sparse.as_mut(),
                        spec_rt.as_mut(),
                        &mut fg,
                        &pending_toks,
                        false,
                        true,
                        temp,
                        cfg.top_p,
                    ) {
                        Ok(Some(first)) => {
                            let ttft_ms = t_turn.elapsed().as_secs_f64() * 1e3;
                            let _ = evt_tx.send(WorkerEvent::Telemetry(fg.telemetry.clone()));
                            fg_generate(
                                &eng,
                                sparse.as_mut(),
                                spec_rt.as_mut(),
                                &tk,
                                &cfg,
                                &mut fg,
                                first,
                                ttft_ms,
                                &cancel_gen,
                                &evt_tx,
                            );
                        }
                        Ok(None) => {}
                        Err(e) => {
                            let _ = evt_tx.send(WorkerEvent::Error(e));
                        }
                    }
                }
            }
        }

        if handled_cmd {
            // Clear `fg_urgent` only after draining every queued foreground command.
            fg_urgent.store(false, Ordering::Release);
            continue;
        }

        // ---------------------------------------------------------------------
        // Priority 2: Cooperative Preemptible Idle-Time Shadow Compilation
        // ---------------------------------------------------------------------
        if shadow_disabled {
            emit_status(ShadowWorkerStatus::Disabled);
            match cmd_rx.recv_timeout(Duration::from_millis(80)) {
                Ok(cmd) => {
                    pending_cmd = Some(cmd);
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => return,
            }
            continue;
        }

        // Check for next queued/stale workspace file while foreground is idle
        let next_target = shadow.lock().ok().and_then(|mut s| s.pop_next_compile());
        let Some(entry) = next_target else {
            force_pack_burst = false;
            // Queue drained: immediately restore fg KV so backup RAM is freed & next turn has 0 ms restore!
            fg.ensure_restored(&eng);
            emit_status(ShadowWorkerStatus::Idle);
            match cmd_rx.recv_timeout(Duration::from_millis(60)) {
                Ok(cmd) => {
                    pending_cmd = Some(cmd);
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => return,
            }
            continue;
        };

        // Ensure foreground KV is safely backed up within the 512 MiB / 16K tok cap before touching GPU!
        // In `Kv256k-Sparse` mode, the foreground conversation lives inside `Kv256kPool`'s own GPU
        // buffers — completely isolated from `eng`, so ZERO backup RAM and ZERO 16K cap apply!
        if sparse.is_none() && fg.pos > 0 && fg.backup.is_none() {
            match FgKvBackup::capture(&eng, fg.pos) {
                Some(bk) => {
                    fg.backup = Some(bk);
                }
                None => {
                    // Active foreground context exceeds backup RAM cap -> NEVER clobber fg KV!
                    if let Ok(mut s) = shadow.lock() {
                        s.mark_requeued(&entry.rel_path, entry.status == ShadowState::Stale);
                    }
                    emit_status(ShadowWorkerStatus::PausedCtxCap { fg_pos: fg.pos });
                    std::thread::sleep(Duration::from_millis(120));
                    continue;
                }
            }
        }

        let was_stale = entry.status == ShadowState::Stale;
        let abs_path = shadow
            .lock()
            .map(|s| s.workdir().join(&entry.rel_path))
            .unwrap_or_else(|_| PathBuf::from(&entry.rel_path));
        let shadow_dir = shadow
            .lock()
            .map(|s| s.shadow_dir().to_path_buf())
            .unwrap_or_else(|_| PathBuf::from(".shadow-ikv"));

        let Some((text, size, mtime_secs, content_hash)) =
            read_indexable_file(&abs_path, &entry.rel_path)
        else {
            if let Ok(mut s) = shadow.lock() {
                let _ = s.mark_deleted(&entry.rel_path);
            }
            continue;
        };

        let doc_text = format_file_document(&entry.rel_path, &text);
        let file_toks = tk.encode(&doc_text, false);
        drop(doc_text);

        if file_toks.is_empty() {
            if let Ok(mut s) = shadow.lock() {
                let _ = s.mark_error(&entry.rel_path, "empty tokens".to_string());
            }
            continue;
        }
        if file_toks.len() + 64 > eng.max_ctx {
            if let Ok(mut s) = shadow.lock() {
                let _ = s.mark_error(
                    &entry.rel_path,
                    format!("{} tok > ctx {}", file_toks.len(), eng.max_ctx),
                );
            }
            continue;
        }

        let ikv_filename = format!("{content_hash:016x}.ikv");
        let out_path = shadow_dir.join(&ikv_filename);
        let out_path_str = out_path.to_string_lossy().to_string();

        if let Ok(mut s) = shadow.lock() {
            s.mark_compiling(&entry.rel_path, 0, file_toks.len());
        }
        emit_status(ShadowWorkerStatus::Packing {
            rel_path: entry.rel_path.clone(),
            done_tok: 0,
            total_tok: file_toks.len(),
        });

        let t_pack = Instant::now();
        let rel_for_cb = entry.rel_path.clone();
        let shadow_cb = Arc::clone(&shadow);
        let evt_cb = evt_tx.clone();
        let prev_ikv_path = shadow
            .lock()
            .ok()
            .and_then(|s| s.previous_ikv_path(&entry.rel_path));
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
            &fg_urgent,
            |done, total| {
                if let Ok(mut s) = shadow_cb.lock() {
                    s.mark_compiling(&rel_for_cb, done, total);
                }
                let _ = evt_cb.send(WorkerEvent::ShadowStatus(ShadowWorkerStatus::Packing {
                    rel_path: rel_for_cb.clone(),
                    done_tok: done,
                    total_tok: total,
                }));
            },
        );

        if sparse.is_some() {
            // Release transient dense KV scratch used by idle packer immediately!
            eng.shrink_kv();
        }

        match outcome {
            Ok(PackOutcome::Preempted) => {
                if let Ok(mut s) = shadow.lock() {
                    s.mark_requeued(&entry.rel_path, was_stale);
                }
                emit_status(ShadowWorkerStatus::PausedGpuActive);
                // Loop immediately so foreground command runs in < 200 ms!
            }
            Ok(PackOutcome::Done(metrics)) => {
                if let Ok(mut s) = shadow.lock() {
                    let _ = s.mark_fresh(
                        &entry.rel_path,
                        content_hash,
                        size,
                        mtime_secs,
                        ikv_filename,
                        metrics.n_tokens,
                        metrics.ikv_file_bytes,
                    );
                }
                let _ = evt_tx.send(WorkerEvent::ShadowFilePacked {
                    rel_path: entry.rel_path,
                    tokens: metrics.n_tokens,
                    disk_bytes: metrics.ikv_file_bytes,
                    ms: t_pack.elapsed().as_secs_f64() * 1e3,
                });
                if !force_pack_burst {
                    // Yield briefly between files so UI stays ultra-smooth
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
            Err(e) => {
                if let Ok(mut s) = shadow.lock() {
                    let _ = s.mark_error(&entry.rel_path, e);
                }
            }
        }
    }
}

/// On-demand foreground compile for `/mount <path>` when the cartridge isn't fresh yet.
#[allow(clippy::too_many_arguments)]
fn compile_single_file_foreground(
    eng: &Engine,
    is_sparse: bool,
    tk: &Tokenizer,
    fg: &mut FgState,
    shadow: &Arc<Mutex<ShadowStore>>,
    rel_path: &str,
    abs_path: &PathBuf,
    kv_format: u32,
    evt_tx: &Sender<WorkerEvent>,
) -> Result<PathBuf, String> {
    let (text, size, mtime_secs, content_hash) = read_indexable_file(abs_path, rel_path)
        .ok_or_else(|| format!("cannot index {rel_path} (missing, empty, binary, or > 512 KiB)"))?;
    let doc_text = format_file_document(rel_path, &text);
    let file_toks = tk.encode(&doc_text, false);
    if file_toks.is_empty() || file_toks.len() + 64 > eng.max_ctx {
        return Err(format!(
            "{rel_path} ({} tok) does not fit in transient pack ctx {}",
            file_toks.len(),
            eng.max_ctx
        ));
    }

    // Back up foreground KV if non-empty in dense mode; sparse mode lives in isolated Kv256kPool!
    let mut temp_backup = None;
    if !is_sparse && fg.pos > 0 {
        temp_backup = Some(
            FgKvBackup::capture(eng, fg.pos).ok_or_else(|| {
                format!(
                    "active context ({} tok) exceeds 512 MiB backup cap; /clear or pre-pack first",
                    fg.pos
                )
            })?,
        );
    }

    let shadow_dir = shadow
        .lock()
        .map(|s| s.shadow_dir().to_path_buf())
        .unwrap_or_else(|_| PathBuf::from(".shadow-ikv"));
    let ikv_filename = format!("{content_hash:016x}.ikv");
    let out_path = shadow_dir.join(&ikv_filename);
    let out_path_str = out_path.to_string_lossy().to_string();

    let prev_ikv_path = shadow
        .lock()
        .ok()
        .and_then(|s| s.previous_ikv_path(rel_path));
    let _ = evt_tx.send(WorkerEvent::Info(format!(
        "compiling {rel_path} ({} tok) -> .shadow-ikv/{ikv_filename}...",
        file_toks.len()
    )));
    static NEVER_PREEMPT: AtomicBool = AtomicBool::new(false);
    let res = match pack_tokens_to_ikv_incremental_preemptible(
        eng,
        tk,
        prev_ikv_path.as_deref(),
        &file_toks,
        rel_path,
        content_hash,
        &out_path_str,
        kv_format,
        true,
        eng.chunk.min(4096),
        &NEVER_PREEMPT,
        |_, _| {},
    ) {
        Ok(PackOutcome::Done(m)) => Ok(m),
        Ok(PackOutcome::Preempted) => Err("unexpected preemption".into()),
        Err(e) => Err(e),
    };

    if let Some(bk) = temp_backup {
        bk.restore(eng);
    } else if is_sparse {
        eng.shrink_kv();
    }

    let metrics = res?;
    if let Ok(mut s) = shadow.lock() {
        let _ = s.mark_fresh(
            rel_path,
            content_hash,
            size,
            mtime_secs,
            ikv_filename,
            metrics.n_tokens,
            metrics.ikv_file_bytes,
        );
    }
    Ok(out_path)
}

#[cfg(test)]
mod gpu_verify_tests {
    use super::*;
    use inkling::kv256k::{DuoHeadConfig, Kv256kConfig, Kv256kPool, Kv256kSession};

    fn softcap(x: f32, cap: f32) -> f32 {
        if cap > 0.0 {
            cap * (x / cap).tanh()
        } else {
            x
        }
    }

    fn argmax(v: &[f32]) -> usize {
        let mut best = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (i, &x) in v.iter().enumerate() {
            if x > bv {
                bv = x;
                best = i;
            }
        }
        best
    }

    fn logit_kl(p_logits: &[f32], q_logits: &[f32]) -> f64 {
        assert_eq!(p_logits.len(), q_logits.len());
        let mp = p_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let mq = q_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let mut zp = 0.0f64;
        let mut zq = 0.0f64;
        for (&a, &b) in p_logits.iter().zip(q_logits.iter()) {
            zp += ((a as f64) - mp).exp();
            zq += ((b as f64) - mq).exp();
        }
        let log_zp = mp + zp.ln();
        let log_zq = mq + zq.ln();
        let mut kl = 0.0f64;
        for (&a, &b) in p_logits.iter().zip(q_logits.iter()) {
            let lp = (a as f64) - log_zp;
            let lq = (b as f64) - log_zq;
            let p = lp.exp();
            if p > 0.0 {
                kl += p * (lp - lq);
            }
        }
        kl.max(0.0)
    }

    fn decode_toks(tk: &Tokenizer, toks: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &t in toks {
            bytes.extend_from_slice(&tk.decode_bytes(t));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn default_model_path() -> String {
        if let Ok(p) = std::env::var("INK_MODEL") {
            return p;
        }
        let home = std::env::var("HOME").unwrap_or_default();
        format!(
            "{home}/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf"
        )
    }

    #[test]
    #[ignore = "requires local Inkling-2-Mini GGUF and Apple Metal GPU (run single-process)"]
    fn gpu_verify_fix1_pinned_and_fix2_chunk_topk() {
        let model = default_model_path();
        assert!(
            std::path::Path::new(&model).exists(),
            "model file not found at {model}"
        );

        let eng = Engine::load(&model, 49152);
        let tk = Tokenizer::load(&eng.g);

        // =========================================================================
        // PART (A): 48-layer Logit KL of prefill_append_chunked (Fix #2 ON vs OFF)
        //           against exact step_one AND exact FP16 Dense!
        // =========================================================================
        println!("\n================================================================================");
        println!("  [PART A] 48-Layer Logit KL: prefill_append_chunked (use_topk=1 vs use_topk=0)");
        println!("================================================================================");

        let needle_head = concat!(
            "<|message_system|><|content_text|>You are a precise technical assistant. ",
            "Answer strictly using the provided records.<|end_message|>",
            "<|message_user|><|content_text|>",
            "CRITICAL ARCHIVE HEADER (Page 1):\n",
            "ARCHIVE_RECORD_ALPHA: vault_key = \"QUARTZ-7741-ORION\"; ",
            "checksum_port = 49213; cipher_suite = \"HELIOS-GCM-9\"; ",
            "owner_node = \"cinder-west-04\".\n",
            "ARCHIVE_RECORD_BETA: backup_key = \"AMBER-3092-VEGA\"; ",
            "mirror_port = 51884; status = \"ACTIVE\".\n\n",
            "--- Background Telemetry Logs ---\n"
        );
        let mut prefix_toks = tk.encode(needle_head, true);
        let filler_topics = [
            "hydrological gauge",
            "cryogenic manifold",
            "seismic array",
            "photonic coupler",
            "thermal baffle",
            "orbital beacon",
        ];
        let mut log_idx = 0usize;
        while prefix_toks.len() < 2688 {
            let mut blk = String::new();
            for _ in 0..6 {
                let topic = filler_topics[log_idx % filler_topics.len()];
                let val = 100.0 + ((log_idx * 41 + 17) % 800) as f64 * 0.11;
                let code = 1000 + (log_idx * 613 + 97) % 8999;
                blk.push_str(&format!(
                    "Log #{log_idx:04}: Routine {topic} check nominal ({val:.2} units, code R-{code}); no anomalies observed.\n"
                ));
                log_idx += 1;
            }
            prefix_toks.extend(tk.encode(&blk, false));
        }
        prefix_toks.truncate(2688); // exact 42 pages x 64 tokens; nfar = (2688+1-1024)/64 = 26 > top_k=8

        // Build a ~200-token chunk that directly queries & builds upon ARCHIVE_RECORD_ALPHA!
        let append_text = concat!(
            "\n--- End of Logs ---\n",
            "Now perform a strict verification audit of ARCHIVE_RECORD_ALPHA from the top header. ",
            "Do not confuse it with ARCHIVE_RECORD_BETA or any routine telemetry logs. ",
            "Specifically verify the four exact fields of ARCHIVE_RECORD_ALPHA: ",
            "1) vault_key, 2) checksum_port, 3) cipher_suite, and 4) owner_node. ",
            "Repeat each field verbatim in one compact summary sentence with exact quotes and numbers. ",
            "Double-check the digits of vault_key (the four digits between the hyphens) and checksum_port ",
            "as well as the exact cipher_suite identifier and owner_node label from ARCHIVE_RECORD_ALPHA.",
            "<|end_message|><|message_model|><|content_text|>",
            "Verification of ARCHIVE_RECORD_ALPHA: vault_key = \""
        );
        let append_toks = tk.encode(append_text, true);
        let n_prefix = prefix_toks.len();
        let n_append = append_toks.len();
        let eval_steps = 16usize;
        let pt = 64usize;
        let top_k_a = 8usize;
        let nfar_a = (n_prefix + 1 - inkling::engine::EXT) / pt;
        println!(
            "  Prefix = {n_prefix} tok ({} pages, nfar={nfar_a}, top_k={top_k_a}) | Append chunk = {n_append} tok | Eval = {eval_steps} steps",
            n_prefix / pt
        );
        assert!(
            nfar_a > top_k_a,
            "Part A must exercise full Stage 1+2 top-k selection (nfar={nfar_a} > top_k={top_k_a})"
        );
        assert!(n_append >= 64, "Append chunk should be >= 64 tokens (got {n_append})");

        // 1. Exact FP16 Dense Engine: prefill prefix, snapshot at n_prefix, then prefill append + decode 16 steps
        let prev_tail = eng.tail.get();
        eng.tail.set(false);
        eng.reset();
        eng.reserve(n_prefix + n_append + eval_steps + 16, false);
        eng.ensure_batch((n_prefix + n_append).min(eng.chunk));
        eng.set_tokens(0, &prefix_toks);
        let mut p0 = 0usize;
        while p0 < n_prefix {
            let t = (n_prefix - p0).min(eng.chunk);
            let cb = eng.gpu.cmd();
            eng.encode_prefill(&cb, p0, t, false, false);
            cb.commit();
            cb.waitUntilCompleted();
            p0 += t;
        }
        let prefix_snap = eng.snapshot();

        // Prefill append_toks on exact FP16 Dense Engine & collect 16 reference logits + tokens
        eng.set_tokens(n_prefix, &append_toks);
        let cb = eng.gpu.cmd();
        eng.encode_prefill(&cb, n_prefix, n_append, true, false);
        cb.commit();
        cb.waitUntilCompleted();
        let mut dense_logits: Vec<Vec<f32>> = Vec::with_capacity(eval_steps);
        let mut ref_toks: Vec<u32> = Vec::with_capacity(eval_steps);
        let lg0: Vec<f32> = eng
            .logits()
            .iter()
            .map(|&x| softcap(x, eng.softcap))
            .collect();
        let mut cur_tok = argmax(&lg0) as u32;
        dense_logits.push(lg0);
        ref_toks.push(cur_tok);
        eng.release_batch();
        for i in 1..eval_steps {
            eng.set_tokens(n_prefix + n_append + i - 1, &[cur_tok]);
            let cb = eng.gpu.cmd();
            eng.encode_step(&cb, n_prefix + n_append + i - 1, true, false);
            cb.commit();
            cb.waitUntilCompleted();
            let lg: Vec<f32> = eng
                .logits()
                .iter()
                .map(|&x| softcap(x, eng.softcap))
                .collect();
            cur_tok = argmax(&lg) as u32;
            dense_logits.push(lg);
            ref_toks.push(cur_tok);
        }
        let dense_text = decode_toks(&tk, &ref_toks);
        println!("  Dense FP16 ref (16 tok): {:?}", dense_text);

        // Helper to run a Sparse path from prefix_snap
        let run_sparse_path = |label: &str, mode: &str| -> (Vec<Vec<f32>>, Vec<u32>, String, f64) {
            eng.restore(&prefix_snap);
            let max_ctx_a = 4096usize;
            let n_pages_a = max_ctx_a.div_ceil(pt) + 8;
            let cfg = Kv256kConfig {
                max_active_batch: 1,
                max_ctx: max_ctx_a,
                page_toks: pt,
                kv_bits: 3,
                top_k_pages: top_k_a,
                use_centroids: true,
                use_wht2_sketch: true,
                use_tiered_swa: true,
                swa_inner_fp16: false,
                use_dc_mean: true,
                duo: DuoHeadConfig::all_retrieval(),
                max_mem_bytes: 1usize << 30,
                sum_pool_pages: n_pages_a,
                hot_full_pages: n_pages_a,
                chunk_cap: 256,
            };
            let mut pool = Kv256kPool::try_new(&eng, cfg).expect("try_new Part A");
            pool.calibrate_dc_mean_from_engine(n_prefix);
            let mut sess = Kv256kSession::new(0);
            pool.load_session_from_engine(&mut sess, n_prefix, 0)
                .expect("load_session_from_engine");

            let t_pf = Instant::now();
            let bulk = &append_toks[..n_append - 1];
            match mode {
                "step_one" => {
                    for &tk_id in bulk {
                        pool.step_one(&mut sess, tk_id, false).expect("step_one");
                    }
                }
                "chunk_topk_on" => {
                    std::env::remove_var("INK_KV256K_NO_CHUNK_TOPK");
                    pool.prefill_append_chunked(&mut sess, bulk, 256)
                        .expect("prefill_append_chunked ON");
                }
                "chunk_topk_off" => {
                    std::env::set_var("INK_KV256K_NO_CHUNK_TOPK", "1");
                    let res = pool.prefill_append_chunked(&mut sess, bulk, 256);
                    std::env::remove_var("INK_KV256K_NO_CHUNK_TOPK");
                    res.expect("prefill_append_chunked OFF");
                }
                _ => unreachable!(),
            }
            let pf_ms = t_pf.elapsed().as_secs_f64() * 1e3;

            // Teacher-forced logits on the exact same 16 steps (step 0 consumes append_toks[n_append-1])
            let mut logits_out = Vec::with_capacity(eval_steps);
            let mut greedy_toks = Vec::with_capacity(eval_steps);
            for i in 0..eval_steps {
                sess.next_tok = if i == 0 {
                    append_toks[n_append - 1]
                } else {
                    ref_toks[i - 1]
                };
                let raw = pool
                    .step_single_logits(&mut sess)
                    .expect("step_single_logits");
                let lg: Vec<f32> = raw.iter().map(|&x| softcap(x, eng.softcap)).collect();
                greedy_toks.push(argmax(&lg) as u32);
                logits_out.push(lg);
            }
            let txt = decode_toks(&tk, &greedy_toks);
            println!("  {label:<26} (pf={pf_ms:6.1} ms) -> {:?}", txt);
            (logits_out, greedy_toks, txt, pf_ms)
        };

        let (step1_lg, step1_toks, _, step1_ms) = run_sparse_path("Sparse step_one (ref)", "step_one");
        let (on_lg, on_toks, _, on_ms) = run_sparse_path("Chunked TopK=ON (Fix #2)", "chunk_topk_on");
        let (off_lg, off_toks, _, off_ms) = run_sparse_path("Chunked TopK=OFF (old)", "chunk_topk_off");

        let summarize_kl = |name: &str, cand: &[Vec<f32>], cand_toks: &[u32], ref_lg: &[Vec<f32>], ref_t: &[u32]| -> (f64, f64, usize) {
            let mut sum = 0.0f64;
            let mut worst = 0.0f64;
            let mut agree = 0usize;
            for i in 0..eval_steps {
                let kl = logit_kl(&ref_lg[i], &cand[i]);
                sum += kl;
                if kl > worst {
                    worst = kl;
                }
                if cand_toks[i] == ref_t[i] {
                    agree += 1;
                }
            }
            let mean = sum / eval_steps as f64;
            let kl0 = logit_kl(&ref_lg[0], &cand[0]);
            println!(
                "    {name:<34} | tok0 KL={kl0:.5} | mean KL={mean:.5} | worst KL={worst:.5} | argmax {agree}/{eval_steps}"
            );
            (mean, worst, agree)
        };

        println!("\n  --- KL vs Sparse step_one (exact per-token Top-K reference) ---");
        let (on_vs_s1_mean, _, on_vs_s1_ag) =
            summarize_kl("Chunked TopK=ON  vs step_one", &on_lg, &on_toks, &step1_lg, &step1_toks);
        let (off_vs_s1_mean, _, off_vs_s1_ag) =
            summarize_kl("Chunked TopK=OFF vs step_one", &off_lg, &off_toks, &step1_lg, &step1_toks);

        println!("\n  --- KL vs Exact FP16 Dense Engine ---");
        let _ = summarize_kl("Sparse  step_one vs Dense FP16", &step1_lg, &step1_toks, &dense_logits, &ref_toks);
        let (on_vs_d_mean, _, on_vs_d_ag) =
            summarize_kl("Chunked TopK=ON  vs Dense FP16", &on_lg, &on_toks, &dense_logits, &ref_toks);
        let (off_vs_d_mean, _, _) =
            summarize_kl("Chunked TopK=OFF vs Dense FP16", &off_lg, &off_toks, &dense_logits, &ref_toks);

        println!(
            "  Speedup: Chunked TopK=ON ({on_ms:.1} ms) vs step_one ({step1_ms:.1} ms) = {:.2}x (TopK=OFF {off_ms:.1} ms)",
            step1_ms / on_ms.max(0.01)
        );
        assert!(
            on_vs_s1_mean < off_vs_s1_mean,
            "Expected Fix #2 Chunked TopK=ON mean KL ({on_vs_s1_mean:.5}) < TopK=OFF ({off_vs_s1_mean:.5}) vs step_one"
        );
        assert!(
            on_vs_d_mean < off_vs_d_mean,
            "Expected Fix #2 Chunked TopK=ON mean KL ({on_vs_d_mean:.5}) < TopK=OFF ({off_vs_d_mean:.5}) vs Dense FP16"
        );
        assert!(
            on_vs_s1_ag >= off_vs_s1_ag && on_vs_s1_ag >= 12 && on_vs_d_ag >= 12,
            "Expected strong argmax agreement with Fix #2 ON (vs step_one={on_vs_s1_ag}/16, vs Dense={on_vs_d_ag}/16)"
        );

        eng.tail.set(prev_tail);
        eng.shrink_kv();

        // =========================================================================
        // PART (B): 4-File .ikv Multi-File Attribution Test (OLD vs Fix #1 + Fix #2)
        // =========================================================================
        println!("\n================================================================================");
        println!("  [PART B] 4-File .ikv Attribution Verification (OLD vs Fix #1 + Fix #2)");
        println!("================================================================================");

        let sparse_ctx = 131_072usize;
        let pt_fix = resolve_sparse_page_toks(sparse_ctx);
        let top_k_fix = resolve_sparse_top_k(0, pt_fix);
        assert_eq!(pt_fix, 64, "Fix #1: 128K context must use page_toks=64");
        assert_eq!(top_k_fix, 128, "Fix #1: pt=64 auto top_k must be 128");

        let sys_prompt = crate::harness::tools::build_system_prompt("inkling-ikv");
        let sys_text = build_initial_system_text(&sys_prompt, 0.0, false);
        let sys_toks = tk.encode(&sys_text, true);

        let shadow_dir = PathBuf::from("/Users/eris/Documents/Programming/temp/sparse/.shadow-ikv");
        let files_spec: [(&str, &str); 4] = [
            ("src/harness.rs", "9ebf5dedfe8ca970.ikv"),
            ("src/harness/tools.rs", "4f737f6c046555c1.ikv"),
            ("src/harness/tui.rs", "db947cf5ba310769.ikv"),
            ("src/harness/shadow.rs", "8f8f42aeff3a0ed7.ikv"),
        ];
        let mut temp_packed: Vec<PathBuf> = Vec::new();
        let mut mount_paths: Vec<(&str, PathBuf)> = Vec::new();
        for &(rel_path, ikv_name) in &files_spec {
            let cand_path = shadow_dir.join(ikv_name);
            let p = if cand_path.exists() {
                cand_path
            } else {
                let src_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(rel_path);
                let text = std::fs::read_to_string(&src_path).expect("read fallback src");
                let doc = crate::ikv::format_file_document(rel_path, &text);
                let ftoks = tk.encode(&doc, false);
                let h = crate::ikv::fnv1a_bytes(text.as_bytes());
                let out_p = std::env::temp_dir().join(format!("inkling_verify_{ikv_name}"));
                crate::ikv::pack_tokens_to_ikv(
                    &eng,
                    &tk,
                    &ftoks,
                    rel_path,
                    h,
                    &out_p.to_string_lossy(),
                    crate::ikv::KV_FMT_WHT_K3V2,
                    true,
                )
                .expect("pack fallback ikv");
                eng.shrink_kv();
                temp_packed.push(out_p.clone());
                out_p
            };
            mount_paths.push((rel_path, p));
        }

        // Realistic ~1,150-token `run_command` build/test log output to push ALL 4 mounted files
        // completely past the 1,024-token local window via `prefill_append_chunked`!
        let mut tool_noise = String::from(
            "<|message_model|>run_command<|content_invoke_tool_json|>{\"command\": \"cargo test --offline -- --nocapture\"}<|end_message|><|content_model_end_sampling|>\
             <|message_tool|>run_command<|content_text|>exit 0 (412 ms)\nRunning unit test suite telemetry:\n",
        );
        for i in 0..42 {
            tool_noise.push_str(&format!(
                "  test bench_case_{i:02} ... ok (0.0{:02}s, ops={}, crc=0x{:08x})\n",
                i % 99,
                1000 + i * 73,
                (i as u32).wrapping_mul(0x9E37_79B9) ^ 0x51A7_2026
            ));
        }
        tool_noise.push_str("test result: ok. 42 passed; 0 failed.\n<|end_message|>");
        tool_noise.push_str(
            "<|message_user|><|content_text|>Do NOT call any tools. Using ONLY the 4 files already read above, give 1 concise bullet per file stating its exact filename, what its top doc-comment describes, and 2 exact Rust type/const/function names defined at the top of that specific file:\n1. src/harness.rs\n2. src/harness/tools.rs\n3. src/harness/tui.rs\n4. src/harness/shadow.rs<|end_message|><|message_model|><|content_text|>",
        );
        let push_toks = tk.encode(&tool_noise, true);

        let run_part_b = |label: &str, pt_b: usize, top_k_b: usize, enable_pins: bool, enable_chunk_topk: bool| -> String {
            println!("\n  --- Running Part B [{label}]: pt={pt_b}, top_k={top_k_b}, pins={enable_pins}, chunk_topk={enable_chunk_topk} ---");
            if enable_chunk_topk {
                std::env::remove_var("INK_KV256K_NO_CHUNK_TOPK");
            } else {
                std::env::set_var("INK_KV256K_NO_CHUNK_TOPK", "1");
            }

            let n_pages_b = sparse_ctx.div_ceil(pt_b) + 8;
            let hot_pages_b = n_pages_b.min(4096);
            let pool_cfg_b = Kv256kConfig {
                max_active_batch: 1,
                max_ctx: sparse_ctx,
                page_toks: pt_b,
                kv_bits: 3,
                top_k_pages: top_k_b,
                use_centroids: true,
                use_wht2_sketch: true,
                use_tiered_swa: true,
                swa_inner_fp16: false,
                use_dc_mean: true,
                duo: DuoHeadConfig::all_retrieval(),
                max_mem_bytes: 3usize << 30,
                sum_pool_pages: n_pages_b,
                hot_full_pages: hot_pages_b,
                chunk_cap: 256,
            };
            let mut pool_b = Kv256kPool::try_new(&eng, pool_cfg_b).expect("try_new Part B");
            let mut sess_b = Kv256kSession::new(0);

            // Prefill system prompt fresh on transient eng scratch (~150 ms) before calibrating K_DC_MEAN & loading
            eng.tail.set(false);
            eng.reset();
            eng.reserve(sys_toks.len().max(64) + 64, false);
            eng.ensure_batch(sys_toks.len().min(eng.chunk));
            eng.set_tokens(0, &sys_toks);
            let mut sp0 = 0usize;
            while sp0 < sys_toks.len() {
                let t = (sys_toks.len() - sp0).min(eng.chunk);
                let cb = eng.gpu.cmd();
                eng.encode_prefill(&cb, sp0, t, false, false);
                cb.commit();
                cb.waitUntilCompleted();
                sp0 += t;
            }
            eng.release_batch();
            eng.tail.set(prev_tail);
            pool_b.calibrate_dc_mean_from_engine(sys_toks.len());
            pool_b
                .load_session_from_engine(&mut sess_b, sys_toks.len(), 0)
                .expect("load system into Part B");
            eng.shrink_kv();

            let max_pinned_b = sparse_max_pinned(&pool_b);
            if enable_pins {
                sess_b.pin_pos_range_capped(0, (2 * pt_b).min(sys_toks.len()), pt_b, max_pinned_b);
                let tail_start = sys_toks.len().saturating_sub(2 * pt_b);
                sess_b.pin_pos_range_capped(
                    tail_start,
                    sys_toks.len().saturating_sub(tail_start),
                    pt_b,
                    max_pinned_b,
                );
            }

            // Initial user turn + Fix #1 user-turn pin
            let user_turn_1 = "<|message_user|><|content_text|>Please read src/harness.rs, src/harness/tools.rs, src/harness/tui.rs, and src/harness/shadow.rs so we can inspect all four modules.<|end_message|>";
            let u1_start = sess_b.pos;
            let u1_toks = tk.encode(user_turn_1, true);
            pool_b
                .prefill_append_chunked(&mut sess_b, &u1_toks, 256)
                .expect("prefill user turn 1");
            if enable_pins {
                sess_b.pin_pos_range_capped(u1_start, (2 * pt_b).min(u1_toks.len()), pt_b, max_pinned_b);
            }

            // Realistic Inkling native tool-call + mounted .ikv tool-result framing (two batches of 2 files, matching session transcript!)
            for batch in mount_paths.chunks(2) {
                let mut call_str = String::new();
                for &(rel_path, _) in batch {
                    call_str.push_str(&format!(
                        "<|message_model|>read_file<|content_invoke_tool_json|>{{\"path\": \"{rel_path}\"}}<|end_message|>"
                    ));
                }
                call_str.push_str("<|content_model_end_sampling|>");
                let call_toks = tk.encode(&call_str, true);
                pool_b
                    .prefill_append_chunked(&mut sess_b, &call_toks, 256)
                    .expect("prefill tool calls");

                for (rel_path, mount_path) in batch {
                    let head_toks = tk.encode("<|message_tool|>read_file<|content_text|>", true);
                    for &tk_id in &head_toks {
                        pool_b.step_one(&mut sess_b, tk_id, false).expect("tool head");
                    }
                    let cart = MountedIkv::open(&mount_path.to_string_lossy()).expect("open mounted ikv");
                    cart.validate_for_engine(&eng).expect("validate ikv");
                    let start_pos = sess_b.pos;
                    let st = stitch_ikv_into_kv256k(&eng, &mut pool_b, &mut sess_b, &cart)
                        .expect("stitch_ikv_into_kv256k");
                    if enable_pins {
                        let pin_start = start_pos.saturating_sub(16);
                        let pin_len = (start_pos + 128).min(st.end_pos).saturating_sub(pin_start);
                        sess_b.pin_pos_range_capped(pin_start, pin_len, pt_b, max_pinned_b);
                    }
                    println!(
                        "    Mounted {:<22} | pos [{:>5}..{:>5}) ({:>5} tok, {:.1} ms) | pinned={}",
                        rel_path,
                        start_pos,
                        st.end_pos,
                        st.mounted_tokens,
                        st.mount_decode_ms,
                        sess_b.pinned_pages.len()
                    );
                    let end_toks = tk.encode("<|end_message|>", true);
                    for &tk_id in &end_toks {
                        pool_b.step_one(&mut sess_b, tk_id, false).expect("tool end");
                    }
                }
            }

            let files_end_pos = sess_b.pos;
            let t_push = Instant::now();
            pool_b
                .prefill_append_chunked(&mut sess_b, &push_toks[..push_toks.len() - 1], 256)
                .expect("prefill_append_chunked push");
            let push_ms = t_push.elapsed().as_secs_f64() * 1e3;
            println!(
                "    Pushed {} tok via prefill_append_chunked ({push_ms:.1} ms) -> pos={} (distance={} > EXT=1024, pinned={})",
                push_toks.len(),
                sess_b.pos + 1,
                sess_b.pos + 1 - files_end_pos,
                sess_b.pinned_pages.len()
            );
            assert!(
                sess_b.pos + 1 - files_end_pos > inkling::engine::EXT,
                "All 4 files must be pushed completely beyond the 1,024-token local window"
            );

            let mut gen_toks = Vec::new();
            let mut tok = pool_b
                .step_one(&mut sess_b, push_toks[push_toks.len() - 1], true)
                .expect("first gen tok");
            for _ in 0..512 {
                if tok == tk.eos {
                    break;
                }
                gen_toks.push(tok);
                tok = pool_b.step_one(&mut sess_b, tok, true).expect("gen tok");
            }
            std::env::remove_var("INK_KV256K_NO_CHUNK_TOPK");
            let answer = decode_toks(&tk, &gen_toks);
            println!("  --- Response [{label}] ---\n{answer}\n  --- End Response [{label}] ---");
            answer
        };

        let _old_answer = run_part_b("OLD (pt=128, topk=64, no-pins, no-chunk-topk)", 128, 64, false, false);
        let fixed_answer = run_part_b("FIXED (pt=64, topk=128, Fix #1 pins + Fix #2 chunk-topk)", pt_fix, top_k_fix, true, true);

        for p in temp_packed {
            let _ = std::fs::remove_file(p);
        }

        // Strict per-file attribution check on FIXED:
        //   - Zero refusals ("not provided" / "not mounted" / "never actually read")
        //   - Every one of the 4 files must be attributed with its own distinct real doc-comment/symbols!
        let low = fixed_answer.to_lowercase();
        let ok_harness = low.contains("src/harness.rs")
            && (low.contains("cooperative gpu")
                || low.contains("preemptible 256-token")
                || low.contains("dual-token telemetry")
                || low.contains("harnessopts")
                || low.contains("run_harness")
                || low.contains("resolve_tui_temp"));
        let ok_tools = low.contains("src/harness/tools.rs")
            && (low.contains("jsonvalue")
                || low.contains("max_read_bytes")
                || low.contains("parsedtoolcall")
                || low.contains("exec_read_file")
                || low.contains("exec_edit_file"));
        let ok_tui = low.contains("src/harness/tui.rs")
            && (low.contains("terminalguard")
                || low.contains("keyevent")
                || low.contains("linestyle")
                || low.contains("transcriptline")
                || low.contains("agentapp")
                || low.contains("run_tui_loop")
                || low.contains("run_plain_loop")
                || low.contains("split-pane ansi tui"));
        let ok_shadow = low.contains("src/harness/shadow.rs")
            && (low.contains("shadowstate")
                || low.contains("shadowentry")
                || low.contains("shadowstats")
                || low.contains("shadowstore")
                || low.contains("tsv manifest"));
        let no_refusal = !low.contains("not provided")
            && !low.contains("not mounted")
            && !low.contains("never actually read");

        println!(
            "  FIXED strict attribution checks: harness={ok_harness} | tools={ok_tools} | tui={ok_tui} | shadow={ok_shadow} | no_refusal={no_refusal}"
        );
        assert!(
            ok_harness && ok_tools && ok_tui && ok_shadow && no_refusal,
            "File-attribution collapse detected! harness={ok_harness}, tools={ok_tools}, tui={ok_tui}, shadow={ok_shadow}, no_refusal={no_refusal}\nAnswer:\n{fixed_answer}"
        );
    }

    #[test]
    #[ignore = "requires local Inkling-2-Mini GGUF and Apple Metal GPU (run single-process)"]
    fn gpu_verify_ikv_range_slicing_kl() {
        use crate::harness::slice::{resolve_line_range, SliceSpec};
        use crate::ikv::{
            format_file_document, map_file_byte_span_to_ikv_tokens, pack_tokens_to_ikv,
            stitch_ikv_slice_dense, stitch_ikv_slice_kv256k, KV_FMT_WHT_K3V2,
        };

        let model = default_model_path();
        assert!(
            std::path::Path::new(&model).exists(),
            "model file not found at {model}"
        );

        let eng = Engine::load(&model, 49152);
        let tk = Tokenizer::load(&eng.g);

        let rel_path = "src/harness/tui.rs";
        let abs_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(rel_path);
        let file_text = std::fs::read_to_string(&abs_path).expect("read src/harness/tui.rs");
        let doc = format_file_document(rel_path, &file_text);
        let file_toks = tk.encode(&doc, false);

        let tmp_ikv = std::env::temp_dir().join(format!(
            "inkling_verify_range_slice_{}.ikv",
            std::process::id()
        ));
        let tmp_ikv_str = tmp_ikv.to_string_lossy().to_string();
        let pack_m = pack_tokens_to_ikv(
            &eng,
            &tk,
            &file_toks,
            rel_path,
            crate::ikv::fnv1a_bytes(doc.as_bytes()),
            &tmp_ikv_str,
            KV_FMT_WHT_K3V2,
            true,
        )
        .expect("pack tui.rs .ikv");
        eng.shrink_kv();

        let cart = MountedIkv::open(&tmp_ikv_str).expect("open packed tui.rs .ikv");
        cart.validate_for_engine(&eng).expect("validate .ikv");
        let all_cart_toks = cart.read_all_tokens().expect("read cart tokens");
        println!(
            "\n================================================================================"
        );
        println!(
            "  HYBRID `.ikv` RANGE-SLICING KL & SPEEDUP VERIFICATION ({rel_path}: {} tok, {:.2} MiB)",
            pack_m.n_tokens,
            pack_m.ikv_file_bytes as f64 / 1048576.0
        );
        println!(
            "================================================================================"
        );

        let sys_toks = tk.encode(
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>\
             <|message_system|><|content_text|>You are a precise Rust code analyzer.<|end_message|>\
             <|message_user|><|content_text|>Inspect this slice of src/harness/tui.rs:<|end_message|>\
             <|message_tool|>run_command<|content_text|>[exit: exit 0, elapsed: 0 ms]\n",
            true,
        );
        let eval_steps = 16usize;

        let make_sparse_pool = |max_ctx_s: usize| -> Kv256kPool<'_> {
            let pt = 64usize;
            let n_pages = max_ctx_s.div_ceil(pt) + 8;
            let cfg = Kv256kConfig {
                max_active_batch: 1,
                max_ctx: max_ctx_s,
                page_toks: pt,
                kv_bits: 4,
                top_k_pages: 128,
                use_centroids: true,
                use_wht2_sketch: true,
                use_tiered_swa: true,
                swa_inner_fp16: false,
                use_dc_mean: true,
                duo: DuoHeadConfig::all_retrieval(),
                max_mem_bytes: 2usize << 30,
                sum_pool_pages: n_pages,
                hot_full_pages: n_pages,
                chunk_cap: 256,
            };
            Kv256kPool::try_new(&eng, cfg).expect("try_new Kv256kPool")
        };

        let eval_dense = |prompt_before: &[u32],
                          slice_mode: Option<(usize, usize, bool, &[u32])>,
                          q_toks: &[u32],
                          ref_toks: Option<&[u32]>|
         -> (Vec<Vec<f32>>, Vec<u32>, f64) {
            let prev_tail = eng.tail.get();
            eng.tail.set(false);
            eng.reset();
            let slice_len = slice_mode
                .map(|(a, b, _, tail)| (b - a) + tail.len())
                .unwrap_or(0);
            let total = prompt_before.len() + slice_len + q_toks.len() + eval_steps + 32;
            eng.reserve(total, false);

            let t0 = Instant::now();
            crate::ikv::prefill_chunks(&eng, prompt_before, 0, false);
            let mut pos = prompt_before.len();
            if let Some((ts, te, load_eof, tail_pf)) = slice_mode {
                let st = stitch_ikv_slice_dense(&eng, &cart, pos, ts, te, load_eof)
                    .expect("stitch_ikv_slice_dense");
                pos = st.end_pos;
                if !tail_pf.is_empty() {
                    crate::ikv::prefill_chunks(&eng, tail_pf, pos, false);
                    pos += tail_pf.len();
                }
            }
            crate::ikv::prefill_chunks(&eng, q_toks, pos, true);
            pos += q_toks.len();
            let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;

            let mut logits_out = Vec::with_capacity(eval_steps);
            let mut greedy_out = Vec::with_capacity(eval_steps);
            for step in 0..eval_steps {
                if step > 0 {
                    let feed = ref_toks.map(|r| r[step - 1]).unwrap_or(greedy_out[step - 1]);
                    eng.set_tokens(pos + step - 1, &[feed]);
                    let cb = eng.gpu.cmd();
                    eng.encode_step(&cb, pos + step - 1, true, false);
                    cb.commit();
                    cb.waitUntilCompleted();
                }
                let lg: Vec<f32> = eng
                    .logits()
                    .iter()
                    .map(|&x| softcap(x, eng.softcap))
                    .collect();
                greedy_out.push(argmax(&lg) as u32);
                logits_out.push(lg);
            }
            eng.release_batch();
            eng.tail.set(prev_tail);
            (logits_out, greedy_out, ttft_ms)
        };

        let eval_sparse = |sys_len_t: &[u32],
                           slice_mode: (usize, usize, bool, &[u32]),
                           q_toks: &[u32],
                           ref_toks: &[u32]|
         -> (Vec<Vec<f32>>, Vec<u32>, f64) {
            let (ts, te, load_eof, tail_pf) = slice_mode;
            let mut pool = make_sparse_pool(16384);
            let mut sess = Kv256kSession::new(0);

            // Init sys prompt on transient eng scratch -> calibrate & load into Kv256kPool
            let prev_tail = eng.tail.get();
            eng.tail.set(false);
            eng.reset();
            eng.reserve(sys_len_t.len().max(64) + 64, false);
            crate::ikv::prefill_chunks(&eng, sys_len_t, 0, false);
            eng.release_batch();
            eng.tail.set(prev_tail);
            pool.calibrate_dc_mean_from_engine(sys_len_t.len());
            pool.load_session_from_engine(&mut sess, sys_len_t.len(), 0)
                .expect("load sys sparse");
            eng.shrink_kv();

            let t0 = Instant::now();
            let _st = stitch_ikv_slice_kv256k(&eng, &mut pool, &mut sess, &cart, ts, te, load_eof)
                .expect("stitch_ikv_slice_kv256k");
            if !tail_pf.is_empty() {
                pool.prefill_append_chunked(&mut sess, tail_pf, 256)
                    .expect("sparse tail prefill");
            }
            if q_toks.len() > 1 {
                pool.prefill_append_chunked(&mut sess, &q_toks[..q_toks.len() - 1], 256)
                    .expect("sparse q prefill");
            }
            let mut logits_out = Vec::with_capacity(eval_steps);
            let mut greedy_out = Vec::with_capacity(eval_steps);
            for step in 0..eval_steps {
                sess.next_tok = if step == 0 {
                    q_toks[q_toks.len() - 1]
                } else {
                    ref_toks[step - 1]
                };
                let raw = pool
                    .step_single_logits(&mut sess)
                    .expect("sparse step_single_logits");
                let lg: Vec<f32> = raw.iter().map(|&x| softcap(x, eng.softcap)).collect();
                greedy_out.push(argmax(&lg) as u32);
                logits_out.push(lg);
            }
            let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
            (logits_out, greedy_out, ttft_ms)
        };

        let report_kl = |tag: &str,
                         cand_lg: &[Vec<f32>],
                         cand_t: &[u32],
                         ref_lg: &[Vec<f32>],
                         ref_t: &[u32],
                         ms: f64,
                         gt_ms: f64|
         -> (f64, usize) {
            let mut sum = 0.0f64;
            let mut worst = 0.0f64;
            let mut worst_i = 0usize;
            let mut agree = 0usize;
            let mut kls = Vec::with_capacity(eval_steps);
            for i in 0..eval_steps {
                let kl = logit_kl(&ref_lg[i], &cand_lg[i]);
                kls.push(kl);
                sum += kl;
                if kl > worst {
                    worst = kl;
                    worst_i = i;
                }
                if cand_t[i] == ref_t[i] {
                    agree += 1;
                }
            }
            let mean = sum / eval_steps as f64;
            let txt = decode_toks(&tk, cand_t);
            println!(
                "  {tag:<36} | {:>6.1} ms ({:>5.2}x) | mean KL={mean:.5} | worst KL={worst:.5} (@{worst_i}) | argmax {agree}/{eval_steps} | {:?}",
                ms,
                gt_ms / ms.max(0.05),
                txt
            );
            (mean, agree)
        };

        // -------------------------------------------------------------------------
        // TEST 1: Hybrid Mid-File Slice (`sed -n '560,1000p' src/harness/tui.rs`)
        //         Query specifically tests recall of symbols STRICTLY inside the
        //         stitched 4,078-token prefix (lines 561..830, >1,024 tok before EOF)!
        // -------------------------------------------------------------------------
        let (_s1, _e1, b0, b1) = resolve_line_range(
            &file_text,
            &SliceSpec::LineRange {
                start: 560,
                end: Some(1000),
            },
        )
        .expect("resolve 560..=1000");
        let mapped_mid = map_file_byte_span_to_ikv_tokens(&cart, &tk, rel_path, &file_text, b0, b1)
            .expect("map mid slice");
        let mid_len = mapped_mid.t_end - mapped_mid.t_start;
        assert!(
            mid_len > EXT + 128,
            "mid-file slice must exceed EXT+128 tokens for hybrid split (got {mid_len})"
        );
        let mid_split = mapped_mid.t_end - EXT;
        // Ask specifically about `drain_worker_events` & `advance_tool_queue` (lines 561 & 809,
        // both strictly inside the stitched prefix, far before the 1,024-tok prefilled tail!)
        let mid_q = tk.encode(
            "<|end_message|><|message_user|><|content_text|>From the slice above, what is the exact name and return type of the method that loops on `self.worker.evt_rx.try_recv()`, and what method name pops `self.pending_tools.pop_front()`? Reply in one short sentence.<|end_message|><|message_model|><|content_text|>",
            true,
        );
        let mut mid_gt_prefix = sys_toks.clone();
        mid_gt_prefix.extend_from_slice(&all_cart_toks[mapped_mid.t_start..mapped_mid.t_end]);

        println!(
            "\n[TEST 1] Hybrid Mid-File Slice `sed -n '560,1000p' {rel_path}` ({mid_len} tok: stitch {} + prefill {EXT}):",
            mid_split - mapped_mid.t_start
        );
        let (mid_gt_lg, mid_gt_t, mid_gt_ms) = eval_dense(&mid_gt_prefix, None, &mid_q, None);
        println!(
            "  Dense Raw Prefill GT                 | {mid_gt_ms:>6.1} ms ( 1.00x) | ref={:?}",
            decode_toks(&tk, &mid_gt_t)
        );
        let (mid_d_lg, mid_d_t, mid_d_ms) = eval_dense(
            &sys_toks,
            Some((
                mapped_mid.t_start,
                mid_split,
                false,
                &all_cart_toks[mid_split..mapped_mid.t_end],
            )),
            &mid_q,
            Some(&mid_gt_t),
        );
        let (mid_d_kl, mid_d_ag) = report_kl(
            "Dense Hybrid .ikv Slice",
            &mid_d_lg,
            &mid_d_t,
            &mid_gt_lg,
            &mid_gt_t,
            mid_d_ms,
            mid_gt_ms,
        );
        let (mid_s_lg, mid_s_t, mid_s_ms) = eval_sparse(
            &sys_toks,
            (
                mapped_mid.t_start,
                mid_split,
                false,
                &all_cart_toks[mid_split..mapped_mid.t_end],
            ),
            &mid_q,
            &mid_gt_t,
        );
        let (mid_s_kl, mid_s_ag) = report_kl(
            "Sparse Kv256k Hybrid .ikv Slice",
            &mid_s_lg,
            &mid_s_t,
            &mid_gt_lg,
            &mid_gt_t,
            mid_s_ms,
            mid_gt_ms,
        );

        // -------------------------------------------------------------------------
        // TEST 2: EOF Tail Slice (`tail -n 450 src/harness/tui.rs`) — 0-Prefill!
        // -------------------------------------------------------------------------
        let (_s2, _e2, tb0, tb1) =
            resolve_line_range(&file_text, &SliceSpec::TailLines(450)).expect("resolve tail 450");
        let mapped_eof =
            map_file_byte_span_to_ikv_tokens(&cart, &tk, rel_path, &file_text, tb0, tb1)
                .expect("map eof slice");
        let eof_t_start = mapped_eof.t_start;
        let eof_t_end = cart.n_tokens();
        let eof_len = eof_t_end - eof_t_start;
        assert!(
            eof_len >= EXT,
            "EOF tail slice must be >= EXT tokens (got {eof_len})"
        );
        let eof_q = tk.encode(
            "<|end_message|><|message_user|><|content_text|>Name the two public loop functions defined near the end of src/harness/tui.rs above.<|end_message|><|message_model|><|content_text|>",
            true,
        );
        let mut eof_gt_prefix = sys_toks.clone();
        eof_gt_prefix.extend_from_slice(&all_cart_toks[eof_t_start..eof_t_end]);

        println!(
            "\n[TEST 2] EOF Tail Slice `tail -n 450 {rel_path}` ({eof_len} tok: 100% stitched, 0 tok prefilled!):"
        );
        let (eof_gt_lg, eof_gt_t, eof_gt_ms) = eval_dense(&eof_gt_prefix, None, &eof_q, None);
        println!(
            "  Dense Raw Prefill GT                 | {eof_gt_ms:>6.1} ms ( 1.00x) | ref={:?}",
            decode_toks(&tk, &eof_gt_t)
        );
        let (eof_d_lg, eof_d_t, eof_d_ms) = eval_dense(
            &sys_toks,
            Some((eof_t_start, eof_t_end, true, &[])),
            &eof_q,
            Some(&eof_gt_t),
        );
        let (eof_d_kl, eof_d_ag) = report_kl(
            "Dense EOF .ikv Slice (0-prefill)",
            &eof_d_lg,
            &eof_d_t,
            &eof_gt_lg,
            &eof_gt_t,
            eof_d_ms,
            eof_gt_ms,
        );
        let (eof_s_lg, eof_s_t, eof_s_ms) = eval_sparse(
            &sys_toks,
            (eof_t_start, eof_t_end, true, &[]),
            &eof_q,
            &eof_gt_t,
        );
        let (eof_s_kl, eof_s_ag) = report_kl(
            "Sparse EOF .ikv Slice (0-prefill)",
            &eof_s_lg,
            &eof_s_t,
            &eof_gt_lg,
            &eof_gt_t,
            eof_s_ms,
            eof_gt_ms,
        );

        let _ = std::fs::remove_file(&tmp_ikv);
        assert!(
            mid_d_kl < 0.25 && mid_s_kl < 0.35 && mid_d_ag >= 12 && mid_s_ag >= 11,
            "Mid-file hybrid slice KL/argmax check failed"
        );
        assert!(
            eof_d_kl < 0.25 && eof_s_kl < 0.35 && eof_d_ag >= 12 && eof_s_ag >= 11,
            "EOF tail slice KL/argmax check failed"
        );
    }
}
