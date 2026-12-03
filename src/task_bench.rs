//! Rigorous 25-Task Long-Context Graded Benchmark Suite (`inkling-ikv task-bench`).
//!
//! Evaluates real task accuracy, TTFT speedup, compression, and sparse-retrieval fidelity
//! strictly **outside the `1,024`-token sliding window** across 5 balanced categories (5 tasks each):
//!   1. Single-Hop Code Lookup   (5 tasks on 4 stitched real `inkling-engine/src/` files)
//!   2. Multi-Hop Cross-File     (5 tasks combining facts across 2-3 stitched real files)
//!   3. Code Logic & Invariants  (5 tasks diagnosing real codebase invariants far back)
//!   4. RULER Variable Tracking  (5 tasks chasing 4-hop pointer chains across 3 stitched files)
//!   5. RULER Multi-Needle       (5 tasks aggregating/filtering/comparing across 3 stitched files)
//!
//! Modes evaluated apples-to-apples on identical token sequences:
//!   - Mode 1: Exact FP16 Raw Prefill (Ground Truth Baseline)
//!   - Mode 2: Pre-Compiled `WHT-K3V2` `.ikv` Multi-File Blind Stitch (`seam = 0`)
//!   - Mode 3: 256K Tiered Sparse Engine (`Kv256kPool`: `WHT-K3V2` + `DC_mean` + `WHT-2bit-sketch` + `Tiered-SWA`, Top-K sparse retrieval)
//!   - Optional Mode 4 (`--with-kv4`): Pre-Compiled `WHT-KV4` `.ikv` Multi-File Blind Stitch (`seam = 0`)

use crate::ikv::{
    fnv1a_bytes, pack_tokens_to_ikv, prefill_chunks, stitch_mounted_ikvs, MountedIkv,
    TempFileGuard, KV_FMT_WHT_K3V2, KV_FMT_WHT_KV4,
};
use inkling::engine::{Engine, EXT};
use inkling::kv256k::{
    proc_phys_footprint_bytes, DuoHeadConfig, Kv256kConfig, Kv256kPool, Kv256kSession,
};
use inkling::sampler::Sampler;
use inkling::session::Session;
use inkling::tokenizer::Tokenizer;
use inkling::metal::{MTLBuffer, MTLCommandBuffer};
use std::path::Path;
use std::time::Instant;

// =============================================================================
// Public Configuration
// =============================================================================

pub struct TaskBenchOpts {
    pub max_new: usize,
    /// `0` = auto (`~12.5%` of far pages, clamped to `16..=48`).
    pub top_k_pages: usize,
    /// Inkling native thinking effort level (`0.0` .. `0.99`, default `0.1`).
    pub effort: f32,
    /// Output path for machine-readable JSON summary.
    pub json_out: String,
    /// Also evaluate a 4th mode: `WHT-KV4` `.ikv` multi-file blind stitch (`seam = 0`).
    pub with_kv4: bool,
}

impl Default for TaskBenchOpts {
    fn default() -> Self {
        Self {
            max_new: 320,
            top_k_pages: 0,
            effort: 0.1,
            json_out: "/tmp/inkling_task_bench_results.json".to_string(),
            with_kv4: false,
        }
    }
}

// =============================================================================
// Deterministic Grading Engine (Strict, Zero-Subjectivity)
// =============================================================================

#[derive(Clone, Copy)]
enum CheckRule {
    /// Case-insensitive word/number-boundary match (any alternative satisfies this requirement).
    /// Prevents `"2"` from matching inside `"210"` or `"12"` from matching inside `"128"`.
    Word(&'static [&'static str]),
    /// Case-insensitive substring match (any alternative satisfies this requirement).
    Sub(&'static [&'static str]),
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn contains_word_ci(haystack_lower: &str, needle_raw: &str) -> bool {
    let needle = needle_raw.to_ascii_lowercase();
    if needle.is_empty() {
        return true;
    }
    let hb = haystack_lower.as_bytes();
    let nb = needle.as_bytes();
    let mut start = 0usize;
    while start + nb.len() <= hb.len() {
        let Some(rel) = haystack_lower[start..].find(&needle) else {
            return false;
        };
        let pos = start + rel;
        let end = pos + nb.len();
        let left_ok = pos == 0 || !is_word_byte(hb[pos - 1]);
        let right_ok = end == hb.len() || !is_word_byte(hb[end]);
        if left_ok && right_ok {
            return true;
        }
        start = pos + 1;
    }
    false
}

fn rule_matches(answer_lower: &str, rule: CheckRule) -> bool {
    match rule {
        CheckRule::Word(alts) => alts.iter().any(|&a| contains_word_ci(answer_lower, a)),
        CheckRule::Sub(alts) => alts
            .iter()
            .any(|&a| answer_lower.contains(&a.to_ascii_lowercase())),
    }
}

fn grade_answer(answer: &str, rules: &[CheckRule]) -> (bool, usize, usize) {
    let trimmed = answer.trim();
    if trimmed.is_empty() {
        return (false, 0, rules.len());
    }
    let lower = trimmed.to_ascii_lowercase();
    let mut matched = 0usize;
    for &r in rules {
        if rule_matches(&lower, r) {
            matched += 1;
        }
    }
    (matched == rules.len(), matched, rules.len())
}

/// Separate `<|content_thinking|>` from `<|content_text|>` so we grade ONLY the final emitted
/// answer text (never accidentally crediting decoys mentioned during internal thinking!).
fn extract_final_answer(tk: &Tokenizer, toks: &[u32]) -> (String, String) {
    let mut think_bytes: Vec<u8> = Vec::new();
    let mut answer_bytes: Vec<u8> = Vec::new();
    let mut in_thinking = false;

    for &t in toks {
        if tk.is_special(t) {
            let raw_b = tk.decode_bytes(t);
            let s = String::from_utf8_lossy(&raw_b);
            match s.as_ref() {
                "<|content_thinking|>" => in_thinking = true,
                "<|content_text|>" => in_thinking = false,
                "<|end_message|>" => in_thinking = false,
                "<|message_model|>" | "<|content_model_end_sampling|>" => {}
                _ => {}
            }
        } else if in_thinking {
            think_bytes.extend_from_slice(&tk.decode_bytes(t));
        } else {
            answer_bytes.extend_from_slice(&tk.decode_bytes(t));
        }
    }

    (
        String::from_utf8_lossy(&answer_bytes).trim().to_string(),
        String::from_utf8_lossy(&think_bytes).trim().to_string(),
    )
}

fn snippet(text: &str, max_chars: usize) -> String {
    let clean: String = text
        .chars()
        .map(|c| if c == '\n' || c == '\r' || c == '\t' { ' ' } else { c })
        .collect();
    let collapsed = clean.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut it = collapsed.chars();
    let head: String = it.by_ref().take(max_chars).collect();
    if it.next().is_some() {
        format!("{head}...")
    } else {
        head
    }
}

// =============================================================================
// Task & Suite Data Structures
// =============================================================================

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Category {
    SingleHopCode,
    MultiHopCode,
    CodeLogic,
    RulerVarTrack,
    RulerMultiNeedle,
}

impl Category {
    const ALL: [Category; 5] = [
        Category::SingleHopCode,
        Category::MultiHopCode,
        Category::CodeLogic,
        Category::RulerVarTrack,
        Category::RulerMultiNeedle,
    ];

    fn name(self) -> &'static str {
        match self {
            Category::SingleHopCode => "Single-Hop Code",
            Category::MultiHopCode => "Multi-Hop Code",
            Category::CodeLogic => "Code Logic",
            Category::RulerVarTrack => "RULER Var-Track",
            Category::RulerMultiNeedle => "RULER Multi-Needle",
        }
    }

    fn short(self) -> &'static str {
        match self {
            Category::SingleHopCode => "SingleHop-Code",
            Category::MultiHopCode => "MultiHop-Code",
            Category::CodeLogic => "Code-Logic",
            Category::RulerVarTrack => "RULER-VT",
            Category::RulerMultiNeedle => "RULER-MN",
        }
    }
}

struct TaskSpec {
    id: &'static str,
    category: Category,
    question: &'static str,
    /// `(file_idx, verbatim_anchor_in_file)` for every required evidence fact.
    anchors: &'static [(usize, &'static str)],
    rules: &'static [CheckRule],
}

struct SuiteFile {
    name: String,
    doc: String,
    toks: Vec<u32>,
}

#[derive(Clone)]
struct ModeRun {
    passed: bool,
    matched_rules: usize,
    total_rules: usize,
    gen_tokens: usize,
    q_ms: f64,
    gen_ms: f64,
    answer: String,
    thinking_chars: usize,
}

struct TaskReport {
    id: String,
    suite: String,
    category: Category,
    min_dist_tok: usize,
    max_dist_tok: usize,
    fp16: ModeRun,
    ikv_k3v2: ModeRun,
    sparse_256k: Option<ModeRun>,
    ikv_kv4: Option<ModeRun>,
}

struct SuiteMetrics {
    name: String,
    n_files: usize,
    n_tasks: usize,
    sys_tokens: usize,
    files_tokens: usize,
    base_tokens: usize,
    n_far_pages: usize,
    sparse_top_k: usize,
    raw_fp16_bytes: u64,
    raw_prefill_ms: f64,
    raw_mean_q_ms: f64,
    k3v2_disk_bytes: u64,
    k3v2_pack_ms: f64,
    k3v2_open_ms: f64,
    k3v2_sys_ms: f64,
    k3v2_stitch_ms: f64,
    k3v2_mean_q_ms: f64,
    k3v2_swa_skipped: usize,
    kv4_disk_bytes: u64,
    kv4_ttft_ms: f64,
}

// =============================================================================
// Suite A (+ C): 4 Real Unmodified `inkling-engine/src/` Source Files (15 Tasks)
// =============================================================================

fn read_real_engine_source(rel: &str) -> Result<String, String> {
    let candidates = [
        format!("../inkling-engine/src/{rel}"),
        format!("inkling-engine/src/{rel}"),
        format!("/Users/eris/Documents/Programming/Projects/inkling-engine/src/{rel}"),
    ];
    for c in &candidates {
        if Path::new(c).is_file() {
            return std::fs::read_to_string(c).map_err(|e| format!("read {c}: {e}"));
        }
    }
    Err(format!(
        "could not locate real inkling-engine source file '{rel}' (tried {:?})",
        candidates
    ))
}

fn build_suite_a_files(tk: &Tokenizer) -> Result<Vec<SuiteFile>, String> {
    // 5 complete, unmodified real source files (~25-27K tokens total).
    // Ordering places `persona.rs` (57.5 KB) + trailing `tokenizer.rs` (9.1 KB, ~2.9K tok) at the end
    // so EVERY single fact across gguf.rs, metal.rs, session.rs, AND all of persona.rs (including
    // run_persona_serve near the end of persona.rs!) sits >= 3,500 to 25,000+ tokens OUTSIDE the
    // 1,024-token SWA window!
    let names = ["gguf.rs", "metal.rs", "session.rs", "persona.rs", "tokenizer.rs"];
    let mut out = Vec::with_capacity(names.len());
    for name in names {
        let src = read_real_engine_source(name)?;
        let mut doc = format!("// === FILE: {name} ===\n{src}");
        if !doc.ends_with('\n') {
            doc.push('\n');
        }
        doc.push('\n');
        // Tokenize code with `parse_special = false` so literal `<|...|>` strings inside persona.rs
        // remain ordinary source tokens and never hijack chat framing.
        let toks = tk.encode(&doc, false);
        out.push(SuiteFile {
            name: name.to_string(),
            doc,
            toks,
        });
    }
    Ok(out)
}

const SUITE_A_TASKS: &[TaskSpec] = &[
    // --- Category 1: Single-Hop Code Lookup (5 tasks) ---
    TaskSpec {
        id: "A01",
        category: Category::SingleHopCode,
        question: "In gguf.rs, what is the exact numeric value of the constant T_Q4_K, and what (bytes_per_block, elements_per_block) tuple does type_block(T_Q4_K) return? Reply concisely with the exact numbers.",
        anchors: &[(0, "pub const T_Q4_K: u32 = 12;")],
        rules: &[
            CheckRule::Word(&["12"]),
            CheckRule::Word(&["144"]),
            CheckRule::Word(&["256"]),
        ],
    },
    TaskSpec {
        id: "A02",
        category: Category::SingleHopCode,
        question: "In metal.rs, what exact MTLMathMode variant and MTLLanguageVersion variant are configured in Gpu::new, and what MTLDispatchType variant is passed in Enc::new? Reply concisely with the exact variant names.",
        anchors: &[
            (1, "opts.setLanguageVersion(MTLLanguageVersion::Version4_0)"),
            (1, "MTLDispatchType::Concurrent"),
        ],
        rules: &[
            CheckRule::Word(&["Fast"]),
            CheckRule::Sub(&["Version4_0", "4_0", "4.0"]),
            CheckRule::Word(&["Concurrent"]),
        ],
    },
    TaskSpec {
        id: "A03",
        category: Category::SingleHopCode,
        question: "In session.rs, in Session::generate's greedy decoding path, what is the maximum number of command buffers kept in flight (the inflight.len() threshold), and what method does Session::generate call on eng at the start to free prefill memory? Reply concisely with the exact number and method name.",
        anchors: &[
            (2, "eng.release_batch()"),
            (2, "if inflight.len() < 2"),
        ],
        rules: &[
            CheckRule::Word(&["2", "two"]),
            CheckRule::Sub(&["release_batch"]),
        ],
    },
    TaskSpec {
        id: "A04",
        category: Category::SingleHopCode,
        question: "In persona.rs, inside PersonaAdapter::load, what is the exact 8-byte magic header string checked on raw[0..8], how is data_start computed from hlen, and what are the maximum allowed LoRA ranks asserted for linear LoRA and MoE LoRA? Reply concisely with the exact values.",
        anchors: &[
            (3, "b\"ILOR0001\""),
            (3, "assert!(rank <= 8"),
        ],
        rules: &[
            CheckRule::Sub(&["ILOR0001"]),
            CheckRule::Sub(&["12 + hlen", "12+hlen", "hlen + 12", "hlen+12"]),
            CheckRule::Word(&["16"]),
            CheckRule::Word(&["8"]),
        ],
    },
    TaskSpec {
        id: "A05",
        category: Category::SingleHopCode,
        question: "In persona.rs, what are the three numeric StructEntry.kind codes (0, 1, 2) and what component category does each code represent? Also state the exact field name of the u32 byte offset inside StructEntry. Reply concisely.",
        anchors: &[(3, "struct StructEntry")],
        rules: &[
            CheckRule::Sub(&["pb_off"]),
            CheckRule::Sub(&["attn", "attention"]),
            CheckRule::Sub(&["mlp"]),
            CheckRule::Sub(&["global", "attn_res"]),
        ],
    },
    // --- Category 2: Multi-Hop Cross-File Reasoning (5 tasks) ---
    TaskSpec {
        id: "A06",
        category: Category::MultiHopCode,
        question: "Cross-referencing gguf.rs and metal.rs: (1) What page size (in bytes) does Gguf::open use to round map_len before calling libc::mmap, and (2) what method on Gpu in metal.rs wraps that mmapped pointer without copying, and what Metal storage mode option does it pass? Reply concisely with exact values and names.",
        anchors: &[
            (0, "let page = 16384usize;"),
            (1, "pub fn buffer_nocopy"),
        ],
        rules: &[
            CheckRule::Word(&["16384", "16,384"]),
            CheckRule::Sub(&["buffer_nocopy", "newBufferWithBytesNoCopy"]),
            CheckRule::Sub(&["StorageModeShared"]),
        ],
    },
    TaskSpec {
        id: "A07",
        category: Category::MultiHopCode,
        question: "Cross-referencing gguf.rs and persona.rs: (1) What type ID and (bytes_per_block, elements_per_block) tuple does gguf.rs define for Q6_K, and (2) what default fallback float value does PersonaAdapter::load in persona.rs use for linear_scale and moe_scale when omitted from the .ilora JSON header? Reply concisely with the exact numbers.",
        anchors: &[
            (0, "pub const T_Q6_K: u32 = 14;"),
            (3, "let linear_scale = hdr.get(\"linear_scale\")"),
        ],
        rules: &[
            CheckRule::Word(&["14"]),
            CheckRule::Word(&["210"]),
            CheckRule::Word(&["256"]),
            CheckRule::Word(&["2.0", "2"]),
        ],
    },
    TaskSpec {
        id: "A08",
        category: Category::MultiHopCode,
        question: "Cross-referencing metal.rs and persona.rs: (1) In metal.rs, what method on Enc dispatches threadgroups using an indirect GPU buffer of 3 uint32 values, and (2) in persona.rs, which method on PersonaHook calls that indirect dispatch method and on which buffer? Reply concisely with the exact method names.",
        anchors: &[
            (1, "pub fn dispatch_indirect"),
            (3, "pub(crate) fn encode_moe_gu_pf_lora"),
        ],
        rules: &[
            CheckRule::Sub(&["dispatch_indirect"]),
            CheckRule::Sub(&["encode_moe_gu_pf_lora"]),
            CheckRule::Sub(&["act_buf"]),
        ],
    },
    TaskSpec {
        id: "A09",
        category: Category::MultiHopCode,
        question: "Cross-referencing session.rs and persona.rs: (1) Which constructor on Session in session.rs is called in run_persona_serve when reuse_len > 0 (instead of Session::new), and (2) what conditions on pcache and bkey must hold for reuse_len to be non-zero in persona.rs? Reply concisely with exact identifier names.",
        anchors: &[
            (2, "pub fn resume("),
            (3, "let reuse_len = if bkey == pcache.blend_key"),
        ],
        rules: &[
            CheckRule::Sub(&["Session::resume", "resume"]),
            CheckRule::Sub(&["blend_key"]),
            CheckRule::Sub(&["starts_with"]),
        ],
    },
    TaskSpec {
        id: "A10",
        category: Category::MultiHopCode,
        question: "Cross-referencing gguf.rs, metal.rs, and session.rs: (1) What formula does Tensor::row_bytes compute in gguf.rs, (2) what command queue method does Gpu::cmd invoke in metal.rs, and (3) what method on eng does Session::prefill call first for --kv-disk handling? Reply concisely with the exact code identifiers.",
        anchors: &[
            (0, "pub fn row_bytes(&self)"),
            (1, "commandBufferWithUnretainedReferences"),
            (2, "self.eng.tier_leave(self.n_past)"),
        ],
        rules: &[
            CheckRule::Sub(&["ne[0]", "type_block"]),
            CheckRule::Sub(&["commandBufferWithUnretainedReferences"]),
            CheckRule::Sub(&["tier_leave"]),
        ],
    },
    // --- Category 3 (Suite C): Code Logic & Architecture Invariants (5 tasks) ---
    TaskSpec {
        id: "C01",
        category: Category::CodeLogic,
        question: "In gguf.rs, what default alignment value is used if \"general.alignment\" is missing from kv metadata, how is data_off computed from r.p and align, and what adjustment is applied to each tensor's file_off before inserting it into the tensors HashMap? Reply concisely.",
        anchors: &[
            (0, "kv.get(\"general.alignment\")"),
            (0, "t.file_off += data_off;"),
        ],
        rules: &[
            CheckRule::Word(&["32"]),
            CheckRule::Sub(&["div_ceil", "align"]),
            CheckRule::Sub(&[
                "file_off += data_off",
                "+= data_off",
                "+ data_off",
                "add data_off",
                "adds data_off",
                "adding data_off",
            ]),
        ],
    },
    TaskSpec {
        id: "C02",
        category: Category::CodeLogic,
        question: "In metal.rs, explain two implementation invariants: (1) how does Gpu::pso cache compiled MTLComputePipelineState objects behind an immutable &self reference, and (2) why does Gpu::buffer_nocopy pass None as the deallocator? Reply concisely.",
        anchors: &[
            (1, "psos: std::cell::RefCell<HashMap<String, Pso>>"),
            (1, "newBufferWithBytesNoCopy_length_options_deallocator"),
        ],
        rules: &[
            CheckRule::Sub(&["RefCell"]),
            CheckRule::Sub(&[
                "munmap",
                "Drop",
                "mmap",
                "externally",
                "owned",
                "caller",
                "not free",
                "does not free",
                "doesn't free",
                "without freeing",
            ]),
        ],
    },
    TaskSpec {
        id: "C03",
        category: Category::CodeLogic,
        question: "In session.rs, what is the role of Session's pending: Option<u32> field between generate() and a subsequent prefill(), and in greedy generate() what happens to the second in-flight command buffer (cb2) when stop becomes true? Reply concisely.",
        anchors: &[
            (2, "pending: Option<u32>"),
            (2, "Some((p2, cb2)) =>"),
        ],
        rules: &[
            CheckRule::Sub(&[
                "pending.take",
                "next prefill",
                "not yet fed",
                "first input",
                "prepend",
                "preceded",
            ]),
            CheckRule::Sub(&["waitUntilCompleted", "wait", "p2 + 1"]),
            CheckRule::Sub(&["pending = None", "None"]),
        ],
    },
    TaskSpec {
        id: "C04",
        category: Category::CodeLogic,
        question: "In persona.rs, inside PersonaHook::set_blend, (1) what ranges are mix and strength clamped to, (2) how are w0 and w1 computed from mix and strength, and (3) under PersonaParts::Attention vs PersonaParts::Mlp, which StructEntry.kind values get non-zero weights and what happens to kind == 2? Reply concisely.",
        anchors: &[
            (3, "pub fn set_blend(&mut self"),
            (3, "(PersonaParts::Attention, 0) =>"),
        ],
        rules: &[
            CheckRule::Word(&["3.0", "3"]),
            CheckRule::Sub(&["1.0 - mix", "1 - mix"]),
            CheckRule::Sub(&[
                "0.0, 0.0",
                "zero",
                "0.0",
                "disabled",
                "excluded",
                "not applied",
                "skipped",
                "ignored",
                "only",
            ]),
        ],
    },
    TaskSpec {
        id: "C05",
        category: Category::CodeLogic,
        question: "In persona.rs, (1) how does sanitize_special neutralize injected Inkling special tokens such as <|end_message|>, and (2) what exact HTTP status code does run_persona_serve return if check_local_headers fails? Reply concisely.",
        anchors: &[
            (3, "fn sanitize_special"),
            (3, "fn check_local_headers"),
        ],
        rules: &[
            CheckRule::Sub(&["200b", "zero-width", "zero width"]),
            CheckRule::Word(&["403"]),
        ],
    },
];

// =============================================================================
// Suite B: RULER Multi-File Variable Tracking & Multi-Needle Aggregation (10 Tasks)
// =============================================================================

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministic, non-repetitive realistic systems/cluster telemetry entry generator.
/// Uses tags completely disjoint from all planted RULER record tags so noise never collides.
fn gen_diverse_log_entry(rng: &mut u64, seq: usize, cluster_tag: &str) -> String {
    const TAGS: &[&str] = &[
        "TELEMETRY",
        "SCHEDULER",
        "NET_PROBE",
        "DISK_SCRUB",
        "HEARTBEAT",
        "THERMAL_LOG",
        "RPC_TRACE",
        "MEM_AUDIT",
    ];
    const SUBSYS: &[&str] = &[
        "metal-cmdq",
        "kv-ring-buf",
        "nvme-nocache",
        "bpe-worker",
        "moe-router",
        "swa-evictor",
        "radix-trie",
        "wht-encoder",
        "page-prefetch",
        "tls-ingress",
        "gossip-mesh",
        "raft-wal",
        "dma-bridge",
        "shader-cache",
        "clk-governor",
        "power-cap",
    ];
    const RACKS: &[&str] = &[
        "R01-N", "R02-N", "R03-E", "R04-E", "R05-S", "R06-S", "R07-W", "R08-W", "R09-C", "R10-C",
        "R11-U", "R12-U",
    ];
    const NOTES: &[&str] = &[
        "buffer watermarks steady after minor compaction cycle",
        "peer checksum matched snapshot epoch without retransmission",
        "queue depth remained below throttle threshold during burst window",
        "background page verify completed with zero ECC corrections",
        "thermal headroom nominal across unified memory controllers",
        "async read-ahead queue drained ahead of wave boundary",
        "scheduler rebalanced worker lanes across NUMA domain",
        "idle power state transition deferred due to active telemetry stream",
        "link utilization balanced after route table convergence",
        "allocator slab fragmentation within target operating envelope",
    ];

    let r0 = splitmix64(rng) as usize;
    let r1 = splitmix64(rng) as usize;
    let r2 = splitmix64(rng) as usize;

    let tag = TAGS[r0 % TAGS.len()];
    let sub = SUBSYS[(r0 / 13) % SUBSYS.len()];
    let rack = RACKS[r1 % RACKS.len()];
    let note = NOTES[(r1 / 17) % NOTES.len()];
    let hour = (seq * 7 + r2) % 24;
    let min = (seq * 13 + (r2 >> 5)) % 60;
    let sec = (seq * 19 + (r2 >> 11)) % 60;
    let load = 12.0 + ((r2 >> 16) % 740) as f64 * 0.1;
    let temp_c = 38.0 + ((r2 >> 26) % 290) as f64 * 0.1;
    let digest = (r0 as u64 ^ ((r1 as u64) << 17)) & 0xFFFF_FFFF;

    format!(
        "2026-11-27T{hour:02}:{min:02}:{sec:02}Z [{tag}] cluster={cluster_tag} seq={seq:05} rack={rack} comp={sub} load={load:.1}% temp={temp_c:.1}C crc=0x{digest:08x} msg=\"{note}\"\n"
    )
}

/// Build one standalone RULER log file targeting `target_toks` tokens, placing each
/// `(target_tok_offset, line)` needle at its exact token offset with diverse non-repetitive entries.
fn build_ruler_file(
    tk: &Tokenizer,
    filename: &str,
    cluster_tag: &str,
    seed: u64,
    target_toks: usize,
    mut planted: Vec<(usize, &'static str)>,
) -> SuiteFile {
    planted.sort_by_key(|&(pos, _)| pos);
    let mut rng = seed;
    let mut doc = format!("// === FILE: {filename} ===\n");
    let mut cur_toks = tk.encode(&doc, false).len();
    let mut seq = 1usize;
    let mut next_plant = 0usize;

    while cur_toks < target_toks || next_plant < planted.len() {
        while next_plant < planted.len() && cur_toks >= planted[next_plant].0 {
            let line = format!("{}\n", planted[next_plant].1);
            cur_toks += tk.encode(&line, false).len();
            doc.push_str(&line);
            next_plant += 1;
        }
        if cur_toks >= target_toks && next_plant >= planted.len() {
            break;
        }
        let mut batch = String::new();
        for _ in 0..4 {
            batch.push_str(&gen_diverse_log_entry(&mut rng, seq, cluster_tag));
            seq += 1;
        }
        cur_toks += tk.encode(&batch, false).len();
        doc.push_str(&batch);
    }
    doc.push('\n');
    let toks = tk.encode(&doc, false);
    SuiteFile {
        name: filename.to_string(),
        doc,
        toks,
    }
}

fn build_suite_b_files(tk: &Tokenizer) -> Vec<SuiteFile> {
    // 3 standalone files (~4,800 tok each = ~14,400 tok total).
    // All planted needles in File 3 sit within tokens [200 .. 1100], leaving >= 3,700 tokens of
    // diverse trailing records so EVERY single fact across all 3 files is strictly > 3,500 tokens
    // OUTSIDE the 1,024-token sliding window!
    let f1 = build_ruler_file(
        tk,
        "cluster_alpha_registry.log",
        "ALPHA",
        0xA1FA_2026_1001,
        4800,
        vec![
            (650, "VAR_SET  SEED_ORION_01 = \"TITAN-KESTREL-841\""),
            (950, "VAR_SET  DECOY_MARS_99 = \"RUST-NEBULA-111\""),
            (1050, "[HEALTH_ALERT] node=NODE-A47 status=CRITICAL subsystem=nvme-ring"),
            (1300, "VAR_SET  ROOT_VULCAN_11 = \"COBALT-FJORD-293\""),
            (1580, "[ASSET_OWNER] asset=SUBSYS-PHOTON lead_engineer=\"Dr. Marcus Lind\""),
            (1680, "[LATENCY_BENCH] service=ingest-gateway p99_ms=142"),
            (1840, "[HEALTH_ALERT] node=NODE-W12 status=WARN subsystem=fan-ctrl"),
            (2020, "[ASSET_OWNER] asset=SUBSYS-CRYOGEN lead_engineer=\"Dr. Nadia Kowalski\""),
            (2260, "VAR_SET  ANCHOR_SOLARIS_21 = \"QUARTZ-VORTEX-617\""),
            (2600, "[QUOTA_GRANT] project=PROJECT-HELIOS gpu_units=125"),
            (2700, "[QUOTA_GRANT] project=PROJECT-ZEPHYR gpu_units=310"),
            (2960, "VAR_SET  BASE_CHRONO_31 = \"AMBER-PRISM-509\""),
            (3220, "[MAINT_SLOT] region=EU-WEST-4 window=03:15UTC reserve_port=19420"),
            (3420, "VAR_LINK PIPE_LYRA_02 = SEED_ORION_01"),
            (3840, "VAR_SET  ORIGIN_APEX_41 = \"ONYX-SUMMIT-734\""),
            (4060, "[HEALTH_ALERT] node=NODE-C19 status=CRITICAL subsystem=rdma-fabric"),
            (4220, "VAR_LINK STAGE_PULSAR_32 = BASE_CHRONO_31"),
        ],
    );

    let f2 = build_ruler_file(
        tk,
        "cluster_beta_routing.log",
        "BETA",
        0xBE7A_2026_2002,
        4800,
        vec![
            (720, "VAR_LINK MIRROR_HELIOS_12 = ROOT_VULCAN_11"),
            (980, "[LATENCY_BENCH] service=kv-stitcher p99_ms=89"),
            (1080, "[ASSET_BUILD] asset=SUBSYS-PLASMA firmware_ver=\"v3.08.2-beta\""),
            (1300, "VAR_LINK RELAY_STRATA_42 = ORIGIN_APEX_41"),
            (1540, "[HEALTH_ALERT] node=NODE-W64 status=DEGRADED subsystem=psu-rail"),
            (1620, "[ASSET_BUILD] asset=SUBSYS-CRYOGEN firmware_ver=\"v4.19.7-rc3\""),
            (1820, "VAR_LINK ROUTE_DRACO_03 = PIPE_LYRA_02"),
            (2080, "VAR_LINK DECOY_VENUS_88 = DECOY_MARS_99"),
            (2180, "[HEALTH_ALERT] node=NODE-F82 status=CRITICAL subsystem=kv-pager"),
            (2460, "VAR_LINK PROXY_ZENITH_22 = ANCHOR_SOLARIS_21"),
            (2760, "[QUOTA_GRANT] project=PROJECT-HELIOS gpu_units=240"),
            (3060, "VAR_LINK TARGET_QUASAR_33 = STAGE_PULSAR_32"),
            (3340, "[QUOTA_GRANT] project=PROJECT-CALYPSO gpu_units=95"),
            (3440, "[MAINT_SLOT] region=US-EAST-7 window=07:40UTC reserve_port=24815"),
            (3660, "VAR_LINK BRIDGE_AETHER_13 = MIRROR_HELIOS_12"),
            (4060, "[LATENCY_BENCH] service=radix-router p99_ms=318"),
            (4340, "VAR_LINK SHARD_DELTA_43 = RELAY_STRATA_42"),
        ],
    );

    let f3 = build_ruler_file(
        tk,
        "cluster_gamma_audit.log",
        "GAMMA",
        0x6A3A_2026_3003,
        4800,
        vec![
            (210, "VAR_LINK VAULT_NIMBUS_23 = PROXY_ZENITH_22"),
            (320, "[HEALTH_ALERT] node=NODE-K53 status=CRITICAL subsystem=thermal-bus"),
            (430, "VAR_LINK FINAL_CYGNUS_KEY = ROUTE_DRACO_03"),
            (500, "[QUOTA_GRANT] project=PROJECT-HELIOS gpu_units=185"),
            (560, "[ASSET_CHECKSUM] asset=SUBSYS-CRYOGEN sha_tag=\"9F4C-E208\""),
            (620, "VAR_LINK ROLLBACK_IMAGE_ID = TARGET_QUASAR_33"),
            (690, "[LATENCY_BENCH] service=cold-fetcher p99_ms=274"),
            (760, "VAR_LINK ACTIVE_BOREAL_TOKEN = BRIDGE_AETHER_13"),
            (830, "[MAINT_SLOT] region=AP-SOUTH-2 window=11:50UTC reserve_port=31608"),
            (910, "VAR_LINK EPOCH_MASTER_SEED = SHARD_DELTA_43"),
            (1030, "VAR_LINK DEPLOY_CERT_TAG = VAULT_NIMBUS_23"),
        ],
    );

    vec![f1, f2, f3]
}

const SUITE_B_TASKS: &[TaskSpec] = &[
    // --- Category 4: RULER Variable Tracking / 4-Hop Pointer Chasing (5 tasks) ---
    TaskSpec {
        id: "B01",
        category: Category::RulerVarTrack,
        question: "Trace the VAR_SET and VAR_LINK assignments across all three cluster log files (cluster_alpha_registry.log, cluster_beta_routing.log, cluster_gamma_audit.log). What exact literal string value does FINAL_CYGNUS_KEY resolve to? Reply concisely with the exact string.",
        anchors: &[
            (0, "SEED_ORION_01"),
            (1, "ROUTE_DRACO_03"),
            (2, "FINAL_CYGNUS_KEY"),
        ],
        rules: &[CheckRule::Sub(&["TITAN-KESTREL-841"])],
    },
    TaskSpec {
        id: "B02",
        category: Category::RulerVarTrack,
        question: "Trace the VAR_SET and VAR_LINK assignments across all three cluster log files. What exact literal string value does ACTIVE_BOREAL_TOKEN resolve to? Reply concisely with the exact string.",
        anchors: &[
            (0, "ROOT_VULCAN_11"),
            (1, "BRIDGE_AETHER_13"),
            (2, "ACTIVE_BOREAL_TOKEN"),
        ],
        rules: &[CheckRule::Sub(&["COBALT-FJORD-293"])],
    },
    TaskSpec {
        id: "B03",
        category: Category::RulerVarTrack,
        question: "Trace the VAR_SET and VAR_LINK assignments across all three cluster log files. What exact literal string value does DEPLOY_CERT_TAG resolve to? Reply concisely with the exact string.",
        anchors: &[
            (0, "ANCHOR_SOLARIS_21"),
            (1, "PROXY_ZENITH_22"),
            (2, "DEPLOY_CERT_TAG"),
        ],
        rules: &[CheckRule::Sub(&["QUARTZ-VORTEX-617"])],
    },
    TaskSpec {
        id: "B04",
        category: Category::RulerVarTrack,
        question: "Trace the VAR_SET and VAR_LINK assignments across all three cluster log files. What exact literal string value does ROLLBACK_IMAGE_ID resolve to? Reply concisely with the exact string.",
        anchors: &[
            (0, "BASE_CHRONO_31"),
            (1, "TARGET_QUASAR_33"),
            (2, "ROLLBACK_IMAGE_ID"),
        ],
        rules: &[CheckRule::Sub(&["AMBER-PRISM-509"])],
    },
    TaskSpec {
        id: "B05",
        category: Category::RulerVarTrack,
        question: "Trace the VAR_SET and VAR_LINK assignments across all three cluster log files. What exact literal string value does EPOCH_MASTER_SEED resolve to? Reply concisely with the exact string.",
        anchors: &[
            (0, "ORIGIN_APEX_41"),
            (1, "SHARD_DELTA_43"),
            (2, "EPOCH_MASTER_SEED"),
        ],
        rules: &[CheckRule::Sub(&["ONYX-SUMMIT-734"])],
    },
    // --- Category 5: RULER Multi-Needle Aggregation / Filtering / Comparison (5 tasks) ---
    TaskSpec {
        id: "B06",
        category: Category::RulerMultiNeedle,
        question: "Across all three cluster log files, find every [HEALTH_ALERT] record with status=CRITICAL (ignoring WARN and DEGRADED) and list all 4 node IDs verbatim. Reply concisely.",
        anchors: &[
            (0, "node=NODE-A47"),
            (0, "node=NODE-C19"),
            (1, "node=NODE-F82"),
            (2, "node=NODE-K53"),
        ],
        rules: &[
            CheckRule::Sub(&["NODE-A47"]),
            CheckRule::Sub(&["NODE-C19"]),
            CheckRule::Sub(&["NODE-F82"]),
            CheckRule::Sub(&["NODE-K53"]),
        ],
    },
    TaskSpec {
        id: "B07",
        category: Category::RulerMultiNeedle,
        question: "Across all three cluster log files, compare all four [LATENCY_BENCH] records. Which service has the highest p99_ms latency, and what is its exact p99_ms value? Reply concisely.",
        anchors: &[
            (0, "service=ingest-gateway"),
            (1, "service=radix-router"),
            (2, "service=cold-fetcher"),
        ],
        rules: &[
            CheckRule::Sub(&["radix-router"]),
            CheckRule::Word(&["318"]),
        ],
    },
    TaskSpec {
        id: "B08",
        category: Category::RulerMultiNeedle,
        question: "Across all three cluster log files, find every [QUOTA_GRANT] entry specifically for PROJECT-HELIOS (ignoring other projects) and compute the exact total sum of its gpu_units. State the 3 values and the exact total sum concisely.",
        anchors: &[
            (0, "project=PROJECT-HELIOS gpu_units=125"),
            (1, "project=PROJECT-HELIOS gpu_units=240"),
            (2, "project=PROJECT-HELIOS gpu_units=185"),
        ],
        rules: &[CheckRule::Word(&["550"])],
    },
    TaskSpec {
        id: "B09",
        category: Category::RulerMultiNeedle,
        question: "Across all three cluster log files, find all three [MAINT_SLOT] entries and report the exact reserve_port for each region (EU-WEST-4, US-EAST-7, AP-SOUTH-2). Reply concisely.",
        anchors: &[
            (0, "reserve_port=19420"),
            (1, "reserve_port=24815"),
            (2, "reserve_port=31608"),
        ],
        rules: &[
            CheckRule::Word(&["19420"]),
            CheckRule::Word(&["24815"]),
            CheckRule::Word(&["31608"]),
        ],
    },
    TaskSpec {
        id: "B10",
        category: Category::RulerMultiNeedle,
        question: "Across all three cluster log files, gather all three metadata fields specifically for SUBSYS-CRYOGEN: lead_engineer, firmware_ver, and sha_tag. Reply concisely with the exact values.",
        anchors: &[
            (0, "asset=SUBSYS-CRYOGEN lead_engineer"),
            (1, "asset=SUBSYS-CRYOGEN firmware_ver"),
            (2, "asset=SUBSYS-CRYOGEN sha_tag"),
        ],
        rules: &[
            CheckRule::Sub(&["Kowalski"]),
            CheckRule::Sub(&["v4.19.7-rc3"]),
            CheckRule::Sub(&["9F4C-E208"]),
        ],
    },
];

// =============================================================================
// Execution Helpers (Engine Snapshot Reuse + Kv256kPool Sparse Execution)
// =============================================================================

fn format_effort_str(e: f32) -> String {
    let v = e.clamp(0.0, 0.99);
    if v <= 0.0 {
        "0".to_string()
    } else {
        format!("{v}")
    }
}

fn build_sys_prompt(suite_desc: &str, effort: f32) -> String {
    let eff = format_effort_str(effort);
    format!(
        "<|message_system|><|content_text|>You are a precise technical analyst. \
         Read the provided {suite_desc} carefully and answer each question accurately using exact identifiers, strings, and numbers verbatim. \
         Keep your final answer direct and concise.<|end_message|>\
         <|message_system|><|content_text|>Thinking effort level: {eff}<|end_message|>\
         <|message_user|><|content_text|>"
    )
}

fn build_question_tokens(tk: &Tokenizer, question: &str, effort: f32) -> Vec<u32> {
    let q_str = if effort <= 0.0 {
        format!("\nQuestion: {question}<|end_message|><|message_model|><|content_text|>")
    } else {
        format!("\nQuestion: {question}<|end_message|>")
    };
    tk.encode(&q_str, true)
}

/// Compute exact `(min_dist_tok, max_dist_tok)` from `base_len` for every evidence anchor of a task.
fn compute_anchor_distances(
    tk: &Tokenizer,
    files: &[SuiteFile],
    file_starts: &[usize],
    base_len: usize,
    task: &TaskSpec,
) -> Result<(usize, usize), String> {
    let mut min_d = usize::MAX;
    let mut max_d = 0usize;
    for &(fi, needle) in task.anchors {
        let f = files
            .get(fi)
            .ok_or_else(|| format!("task {} invalid file_idx {fi}", task.id))?;
        let byte_off = f.doc.find(needle).ok_or_else(|| {
            format!(
                "task {} anchor {:?} not found in file '{}'",
                task.id, needle, f.name
            )
        })?;
        let tok_in_file = tk.encode(&f.doc[..byte_off], false).len();
        let gpos = file_starts[fi] + tok_in_file;
        let dist = base_len.saturating_sub(gpos);
        min_d = min_d.min(dist);
        max_d = max_d.max(dist);
    }
    Ok((min_d, max_d))
}

/// Evaluate one task on `Engine` starting from `base_snap` at `base_len` (`kv_full[0..base_len]` immutable).
fn eval_task_on_engine(
    eng: &Engine,
    tk: &Tokenizer,
    base_snap: &(Vec<u8>, Vec<u8>),
    base_len: usize,
    q_toks: &[u32],
    rules: &[CheckRule],
    max_new: usize,
) -> ModeRun {
    eng.restore(base_snap);
    let mut sess = Session::resume(eng, tk, base_len);

    let t_q = Instant::now();
    let first = sess.prefill(q_toks);
    let q_ms = t_q.elapsed().as_secs_f64() * 1e3;

    let mut sampler = Sampler::new(0.0, 64, 0.95, eng.softcap, 42);
    let mut gen_toks: Vec<u32> = Vec::with_capacity(max_new);
    let t_g = Instant::now();
    let max_gen = max_new.min(sess.ctx_left().saturating_sub(2));
    if max_gen > 0 {
        sess.generate(first, max_gen, &mut sampler, |tok| {
            gen_toks.push(tok);
            true
        });
    }
    let gen_ms = t_g.elapsed().as_secs_f64() * 1e3;

    let (answer, thinking) = extract_final_answer(tk, &gen_toks);
    let (passed, matched_rules, total_rules) = grade_answer(&answer, rules);
    ModeRun {
        passed,
        matched_rules,
        total_rules,
        gen_tokens: gen_toks.len(),
        q_ms,
        gen_ms,
        answer,
        thinking_chars: thinking.len(),
    }
}

/// Advance a single `Kv256kSession` by one token using fused GPU argmax and summarize any completed page.
fn kv256k_step_one(pool: &mut Kv256kPool, sess: &mut Kv256kSession, tok_in: u32) -> Result<u32, String> {
    sess.next_tok = tok_in;
    let (cb, pinned) =
        pool.upload_and_encode_decode_step(std::slice::from_mut(sess), 0, 0, 1, 0)?;
    cb.commit();
    cb.waitUntilCompleted();
    pool.unpin_pids(&pinned);
    let pred = unsafe { *(pool.toks[1].contents().as_ptr() as *const i32) } as u32;
    sess.pos += 1;
    let pt = pool.cfg.page_toks;
    if sess.pos % pt == 0 {
        let lp = sess.pos / pt - 1;
        if lp < sess.sum_pages.len() && sess.sum_pages[lp] == u32::MAX {
            if let Some(hot_pid) = pool.lru.peek_hot(sess.logical_pages[lp]) {
                let spid = pool.alloc_sum_page()?;
                pool.summarize_completed_page(hot_pid, spid, pt as u32);
                sess.sum_pages[lp] = spid;
            }
        }
    }
    Ok(pred)
}

/// Evaluate one task using the real 256K Tiered Sparse-Retrieval Engine (`Kv256kPool`):
/// `WHT-K3V2` + `DC_mean` + `WHT-2bit-sketch` + `Tiered-SWA` + `Top-K` sparse page retrieval + `WHT-4bit` centroids.
/// Loads directly from exact FP16 `eng` at `base_len` (BEFORE `q_toks`) and feeds EVERY question
/// token AND generated token through genuine sparse-WHT 48-layer decode!
#[allow(clippy::too_many_arguments)]
fn eval_task_on_kv256k(
    eng: &Engine,
    tk: &Tokenizer,
    base_snap: &(Vec<u8>, Vec<u8>),
    base_len: usize,
    q_toks: &[u32],
    rules: &[CheckRule],
    max_new: usize,
    top_k_pages: usize,
) -> Result<ModeRun, String> {
    eng.restore(base_snap);
    let pt = 64usize;
    let max_ctx_task = (base_len + q_toks.len() + max_new + 64).div_ceil(64) * 64;
    let n_pages_need = max_ctx_task.div_ceil(pt) + 4;

    let cfg = Kv256kConfig {
        max_active_batch: 1,
        max_ctx: max_ctx_task,
        page_toks: pt,
        kv_bits: 3, // WHT-K3V2
        top_k_pages,
        use_centroids: true,
        use_wht2_sketch: true,
        use_tiered_swa: true,
        swa_inner_fp16: false, // Headline 38.8 MiB/inst Tiered SWA (inner 256 int8 + outer 768 WHT-K2V2)
        use_dc_mean: true,
        duo: DuoHeadConfig::all_retrieval(),
        max_mem_bytes: 2usize << 30,
        sum_pool_pages: n_pages_need,
        hot_full_pages: n_pages_need,
        chunk_cap: 0,
    };

    let mut pool = Kv256kPool::try_new(eng, cfg)?;
    pool.calibrate_dc_mean_from_engine(base_len);
    let mut sess = Kv256kSession::new(0);
    pool.load_session_from_engine(&mut sess, base_len, q_toks[0])?;

    // Feed all question tokens through genuine sparse WHT-K3V2 + WHT-2bit-sketch + Tiered-SWA
    let t_q = Instant::now();
    let mut pred = 0u32;
    for &qt in q_toks {
        pred = kv256k_step_one(&mut pool, &mut sess, qt)?;
    }
    let q_ms = t_q.elapsed().as_secs_f64() * 1e3;

    // Free-running greedy generation through genuine sparse 256K engine
    let t_g = Instant::now();
    let mut gen_toks: Vec<u32> = Vec::with_capacity(max_new);
    let mut cur_tok = pred;
    for _ in 0..max_new {
        if cur_tok == tk.eos {
            break;
        }
        gen_toks.push(cur_tok);
        if gen_toks.len() >= max_new {
            break;
        }
        cur_tok = kv256k_step_one(&mut pool, &mut sess, cur_tok)?;
    }
    let gen_ms = t_g.elapsed().as_secs_f64() * 1e3;

    let (answer, thinking) = extract_final_answer(tk, &gen_toks);
    let (passed, matched_rules, total_rules) = grade_answer(&answer, rules);
    Ok(ModeRun {
        passed,
        matched_rules,
        total_rules,
        gen_tokens: gen_toks.len(),
        q_ms,
        gen_ms,
        answer,
        thinking_chars: thinking.len(),
    })
}

// =============================================================================
// Suite Runner
// =============================================================================

#[allow(clippy::too_many_arguments)]
fn run_suite(
    eng: &Engine,
    tk: &Tokenizer,
    suite_name: &str,
    suite_desc: &str,
    files: &[SuiteFile],
    tasks: &[TaskSpec],
    opts: &TaskBenchOpts,
    tmp: &mut TempFileGuard,
) -> Result<(SuiteMetrics, Vec<TaskReport>), String> {
    let sys_prompt = build_sys_prompt(suite_desc, opts.effort);
    let sys_toks = tk.encode(&sys_prompt, true);

    let mut file_starts = Vec::with_capacity(files.len());
    let mut cur = sys_toks.len();
    for f in files {
        file_starts.push(cur);
        cur += f.toks.len();
    }
    let base_len = cur;
    let files_tokens = base_len - sys_toks.len();

    let q_toks_list: Vec<Vec<u32>> = tasks
        .iter()
        .map(|t| build_question_tokens(tk, t.question, opts.effort))
        .collect();
    let max_q_len = q_toks_list.iter().map(|q| q.len()).max().unwrap_or(64);
    let need_ctx = base_len + max_q_len + opts.max_new + 64;
    if need_ctx > eng.max_ctx {
        return Err(format!(
            "Suite '{suite_name}' needs {need_ctx} ctx tokens (base={base_len}, max_q={max_q_len}, max_new={}), but engine max_ctx={}; pass -c {}",
            opts.max_new,
            eng.max_ctx,
            need_ctx.div_ceil(64) * 64
        ));
    }

    // Verify EVERY single task's evidence sits STRICTLY outside the 1,024-token SWA window!
    let mut anchor_dists: Vec<(usize, usize)> = Vec::with_capacity(tasks.len());
    for t in tasks {
        let (min_d, max_d) = compute_anchor_distances(tk, files, &file_starts, base_len, t)?;
        if min_d <= EXT {
            return Err(format!(
                "Benchmark integrity error: task {} closest evidence is only {} tok from end (must be > EXT={})",
                t.id, min_d, EXT
            ));
        }
        anchor_dists.push((min_d, max_d));
    }

    let n_far_pages = base_len.saturating_sub(EXT) / 64;
    let sparse_top_k = if opts.top_k_pages > 0 {
        opts.top_k_pages.clamp(1, 128).min(n_far_pages.max(1))
    } else {
        (n_far_pages / 8).clamp(16, 48).min(n_far_pages.max(1))
    };

    println!("\n==========================================================================================================");
    println!(
        "  SUITE {suite_name}: {} files | {} file tok + {} sys tok = {} base tok | {} tasks (all evidence > {EXT} tok!)",
        files.len(),
        files_tokens,
        sys_toks.len(),
        base_len,
        tasks.len()
    );
    for (i, f) in files.iter().enumerate() {
        println!(
            "    File {}: {:<28} {:>6} tok  (offset {}..{}, dist from end {}..{} tok)",
            i + 1,
            f.name,
            f.toks.len(),
            file_starts[i],
            file_starts[i] + f.toks.len(),
            base_len - (file_starts[i] + f.toks.len()),
            base_len - file_starts[i]
        );
    }
    println!(
        "    Kv256k-Sparse budget: Top-K = {sparse_top_k} / {n_far_pages} far pages ({:.1}% active, {:.1}% pruned to WHT-4bit centroids)",
        100.0 * sparse_top_k as f64 / n_far_pages.max(1) as f64,
        100.0 * (1.0 - sparse_top_k as f64 / n_far_pages.max(1) as f64)
    );
    println!("==========================================================================================================");

    // -------------------------------------------------------------------------
    // MODE 1: Exact FP16 Raw Prefill (Ground Truth Baseline)
    // -------------------------------------------------------------------------
    let mut base_toks = Vec::with_capacity(base_len);
    base_toks.extend_from_slice(&sys_toks);
    for f in files {
        base_toks.extend_from_slice(&f.toks);
    }

    let prev_tail = eng.tail.get();
    eng.tail.set(false);
    eng.reset();
    eng.reserve(need_ctx, false);

    let t_pf = Instant::now();
    prefill_chunks(eng, &base_toks, 0, false);
    let raw_prefill_ms = t_pf.elapsed().as_secs_f64() * 1e3;
    eng.release_batch();
    let raw_snap = eng.snapshot();
    println!(
        "\n  [Mode 1: FP16 Raw] Prefilled {} tok in {:.1} ms ({:.0} tok/s) | RSS {:.2} GiB",
        base_len,
        raw_prefill_ms,
        base_len as f64 / (raw_prefill_ms / 1e3).max(1e-9),
        proc_phys_footprint_bytes() as f64 / (1u64 << 30) as f64
    );

    let mut fp16_runs: Vec<ModeRun> = Vec::with_capacity(tasks.len());
    for (idx, t) in tasks.iter().enumerate() {
        let r = eval_task_on_engine(
            eng,
            tk,
            &raw_snap,
            base_len,
            &q_toks_list[idx],
            t.rules,
            opts.max_new,
        );
        println!(
            "    FP16   {} [{}] dist={:>5}t | {} ({}/{}) | {:>3} tok ({:.0}ms) | {}",
            t.id,
            t.category.short(),
            anchor_dists[idx].0,
            if r.passed { "PASS" } else { "FAIL" },
            r.matched_rules,
            r.total_rules,
            r.gen_tokens,
            r.gen_ms,
            snippet(&r.answer, 56)
        );
        fp16_runs.push(r);
    }
    let raw_mean_q_ms =
        fp16_runs.iter().map(|r| r.q_ms).sum::<f64>() / fp16_runs.len().max(1) as f64;

    // -------------------------------------------------------------------------
    // MODE 3: 256K Tiered Sparse Engine (`Kv256kPool`, while `eng` still holds exact FP16 KV!)
    // -------------------------------------------------------------------------
    let mut sparse_runs: Vec<Option<ModeRun>> = vec![None; tasks.len()];
    if eng.hgemm {
        println!(
            "\n  [Mode 3: Kv256k-Sparse] WHT-K3V2 + DC_mean + WHT-2bit-sketch + Tiered-SWA (Top-K={sparse_top_k}/{n_far_pages} pages, {:.1}% active):",
            100.0 * sparse_top_k as f64 / n_far_pages.max(1) as f64
        );
        for (idx, t) in tasks.iter().enumerate() {
            match eval_task_on_kv256k(
                eng,
                tk,
                &raw_snap,
                base_len,
                &q_toks_list[idx],
                t.rules,
                opts.max_new,
                sparse_top_k,
            ) {
                Ok(r) => {
                    println!(
                        "    SPARSE {} [{}] dist={:>5}t | {} ({}/{}) | {:>3} tok ({:.0}ms) | {}",
                        t.id,
                        t.category.short(),
                        anchor_dists[idx].0,
                        if r.passed { "PASS" } else { "FAIL" },
                        r.matched_rules,
                        r.total_rules,
                        r.gen_tokens,
                        r.gen_ms,
                        snippet(&r.answer, 56)
                    );
                    sparse_runs[idx] = Some(r);
                }
                Err(e) => {
                    eprintln!("    SPARSE {} SKIPPED: {e}", t.id);
                }
            }
        }
    } else {
        println!("\n  [Mode 3: Kv256k-Sparse] SKIPPED (requires M5 fp16 tensor path)");
    }

    // Free raw FP16 snapshot before packing cartridges to keep working RAM strictly minimal!
    drop(raw_snap);

    // -------------------------------------------------------------------------
    // Pack Each File COMPLETELY STANDALONE into `/tmp/inkling_tb_*.ikv` (`WHT-K3V2`, prefix-conditioned)
    // -------------------------------------------------------------------------
    let pid = std::process::id();
    let tag = suite_name.to_ascii_lowercase().replace(' ', "_");
    let mut k3v2_paths = Vec::with_capacity(files.len());
    let mut k3v2_disk_bytes = 0u64;
    let mut raw_fp16_bytes = 0u64;
    let mut k3v2_pack_ms = 0.0f64;

    println!(
        "\n  [Pack] Compiling {} standalone WHT-K3V2 .ikv cartridges (zero cross-file or prompt knowledge)...",
        files.len()
    );
    for (i, f) in files.iter().enumerate() {
        let p = tmp.track(format!("/tmp/inkling_tb_{pid}_{tag}_k3v2_f{i}.ikv"));
        let m = pack_tokens_to_ikv(
            eng,
            tk,
            &f.toks,
            &f.name,
            fnv1a_bytes(f.doc.as_bytes()),
            &p,
            KV_FMT_WHT_K3V2,
            true,
        )?;
        k3v2_disk_bytes += m.ikv_file_bytes;
        raw_fp16_bytes += m.raw_fp16_bytes;
        k3v2_pack_ms += m.prefill_ms + m.pack_write_ms;
        k3v2_paths.push(p);
    }

    // -------------------------------------------------------------------------
    // MODE 2: Pre-Compiled `WHT-K3V2` `.ikv` Multi-File Blind Stitch (`seam = 0`)
    // -------------------------------------------------------------------------
    eng.tail.set(false);
    eng.reset();
    eng.reserve(need_ctx, false);

    let t_open = Instant::now();
    let carts_k3v2: Vec<MountedIkv> = k3v2_paths
        .iter()
        .map(|p| MountedIkv::open(p))
        .collect::<Result<Vec<_>, _>>()?;
    let k3v2_open_ms = t_open.elapsed().as_secs_f64() * 1e3;

    let t_sys = Instant::now();
    prefill_chunks(eng, &sys_toks, 0, false);
    let k3v2_sys_ms = t_sys.elapsed().as_secs_f64() * 1e3;

    let st_k3v2 = stitch_mounted_ikvs(eng, &carts_k3v2, sys_toks.len(), 0)?;
    assert_eq!(st_k3v2.end_pos, base_len);
    eng.release_batch();
    let k3v2_snap = eng.snapshot();
    drop(carts_k3v2);

    println!(
        "\n  [Mode 2: IKV-K3V2 seam=0] Mounted {} tok ({:.2} MiB disk, {:.2}x vs FP16, {} SWA skipped) in {:.1} ms (open {:.1} + sys {:.1} + stitch {:.1}) | {:.1}x faster than raw prefill!",
        st_k3v2.mounted_tokens,
        k3v2_disk_bytes as f64 / 1048576.0,
        raw_fp16_bytes as f64 / k3v2_disk_bytes.max(1) as f64,
        st_k3v2.swa_files_skipped,
        k3v2_open_ms + k3v2_sys_ms + st_k3v2.mount_decode_ms,
        k3v2_open_ms,
        k3v2_sys_ms,
        st_k3v2.mount_decode_ms,
        raw_prefill_ms / (k3v2_open_ms + k3v2_sys_ms + st_k3v2.mount_decode_ms).max(0.05)
    );

    let mut k3v2_runs: Vec<ModeRun> = Vec::with_capacity(tasks.len());
    for (idx, t) in tasks.iter().enumerate() {
        let r = eval_task_on_engine(
            eng,
            tk,
            &k3v2_snap,
            base_len,
            &q_toks_list[idx],
            t.rules,
            opts.max_new,
        );
        println!(
            "    K3V2   {} [{}] dist={:>5}t | {} ({}/{}) | {:>3} tok ({:.0}ms) | {}",
            t.id,
            t.category.short(),
            anchor_dists[idx].0,
            if r.passed { "PASS" } else { "FAIL" },
            r.matched_rules,
            r.total_rules,
            r.gen_tokens,
            r.gen_ms,
            snippet(&r.answer, 56)
        );
        k3v2_runs.push(r);
    }
    let k3v2_mean_q_ms =
        k3v2_runs.iter().map(|r| r.q_ms).sum::<f64>() / k3v2_runs.len().max(1) as f64;
    drop(k3v2_snap);

    // -------------------------------------------------------------------------
    // OPTIONAL MODE 4: `WHT-KV4` `.ikv` Multi-File Blind Stitch (`seam = 0`)
    // -------------------------------------------------------------------------
    let mut kv4_runs: Vec<Option<ModeRun>> = vec![None; tasks.len()];
    let mut kv4_disk_bytes = 0u64;
    let mut kv4_ttft_ms = 0.0f64;
    if opts.with_kv4 {
        let mut kv4_paths = Vec::with_capacity(files.len());
        for (i, f) in files.iter().enumerate() {
            let p = tmp.track(format!("/tmp/inkling_tb_{pid}_{tag}_kv4_f{i}.ikv"));
            let m = pack_tokens_to_ikv(
                eng,
                tk,
                &f.toks,
                &f.name,
                fnv1a_bytes(f.doc.as_bytes()),
                &p,
                KV_FMT_WHT_KV4,
                true,
            )?;
            kv4_disk_bytes += m.ikv_file_bytes;
            kv4_paths.push(p);
        }

        eng.tail.set(false);
        eng.reset();
        eng.reserve(need_ctx, false);

        let t_open = Instant::now();
        let carts_kv4: Vec<MountedIkv> = kv4_paths
            .iter()
            .map(|p| MountedIkv::open(p))
            .collect::<Result<Vec<_>, _>>()?;
        let open_ms = t_open.elapsed().as_secs_f64() * 1e3;

        let t_sys = Instant::now();
        prefill_chunks(eng, &sys_toks, 0, false);
        let sys_ms = t_sys.elapsed().as_secs_f64() * 1e3;

        let st_kv4 = stitch_mounted_ikvs(eng, &carts_kv4, sys_toks.len(), 0)?;
        eng.release_batch();
        let kv4_snap = eng.snapshot();
        drop(carts_kv4);

        println!(
            "\n  [Mode 4: IKV-KV4 seam=0] Mounted {} tok ({:.2} MiB disk, {:.2}x vs FP16) in {:.1} ms:",
            st_kv4.mounted_tokens,
            kv4_disk_bytes as f64 / 1048576.0,
            raw_fp16_bytes as f64 / kv4_disk_bytes.max(1) as f64,
            open_ms + sys_ms + st_kv4.mount_decode_ms
        );
        let mut q_sum = 0.0f64;
        for (idx, t) in tasks.iter().enumerate() {
            let r = eval_task_on_engine(
                eng,
                tk,
                &kv4_snap,
                base_len,
                &q_toks_list[idx],
                t.rules,
                opts.max_new,
            );
            q_sum += r.q_ms;
            println!(
                "    KV4    {} [{}] dist={:>5}t | {} ({}/{}) | {:>3} tok ({:.0}ms) | {}",
                t.id,
                t.category.short(),
                anchor_dists[idx].0,
                if r.passed { "PASS" } else { "FAIL" },
                r.matched_rules,
                r.total_rules,
                r.gen_tokens,
                r.gen_ms,
                snippet(&r.answer, 56)
            );
            kv4_runs[idx] = Some(r);
        }
        kv4_ttft_ms =
            open_ms + sys_ms + st_kv4.mount_decode_ms + q_sum / tasks.len().max(1) as f64;
        drop(kv4_snap);
    }

    eng.release_batch();
    eng.tail.set(prev_tail);
    eng.shrink_kv();

    let mut reports = Vec::with_capacity(tasks.len());
    for idx in 0..tasks.len() {
        reports.push(TaskReport {
            id: tasks[idx].id.to_string(),
            suite: suite_name.to_string(),
            category: tasks[idx].category,
            min_dist_tok: anchor_dists[idx].0,
            max_dist_tok: anchor_dists[idx].1,
            fp16: fp16_runs[idx].clone(),
            ikv_k3v2: k3v2_runs[idx].clone(),
            sparse_256k: sparse_runs[idx].clone(),
            ikv_kv4: kv4_runs[idx].clone(),
        });
    }

    let metrics = SuiteMetrics {
        name: suite_name.to_string(),
        n_files: files.len(),
        n_tasks: tasks.len(),
        sys_tokens: sys_toks.len(),
        files_tokens,
        base_tokens: base_len,
        n_far_pages,
        sparse_top_k,
        raw_fp16_bytes,
        raw_prefill_ms,
        raw_mean_q_ms,
        k3v2_disk_bytes,
        k3v2_pack_ms,
        k3v2_open_ms,
        k3v2_sys_ms,
        k3v2_stitch_ms: st_k3v2.mount_decode_ms,
        k3v2_mean_q_ms,
        k3v2_swa_skipped: st_k3v2.swa_files_skipped,
        kv4_disk_bytes,
        kv4_ttft_ms,
    };

    Ok((metrics, reports))
}

// =============================================================================
// Clean JSON Serialization (Zero Extra Crate Dependencies)
// =============================================================================

fn json_esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn write_json_report(
    path: &str,
    opts: &TaskBenchOpts,
    suites: &[SuiteMetrics],
    reports: &[TaskReport],
    total_wall_s: f64,
) -> Result<(), String> {
    let mut j = String::with_capacity(32768);
    let n_total = reports.len();
    let fp16_pass = reports.iter().filter(|r| r.fp16.passed).count();
    let k3v2_pass = reports.iter().filter(|r| r.ikv_k3v2.passed).count();
    let sparse_avail = reports.iter().filter(|r| r.sparse_256k.is_some()).count();
    let sparse_pass = reports
        .iter()
        .filter(|r| r.sparse_256k.as_ref().is_some_and(|m| m.passed))
        .count();
    let kv4_avail = reports.iter().filter(|r| r.ikv_kv4.is_some()).count();
    let kv4_pass = reports
        .iter()
        .filter(|r| r.ikv_kv4.as_ref().is_some_and(|m| m.passed))
        .count();

    j.push_str("{\n");
    j.push_str(&format!(
        "  \"benchmark\": \"inkling-ikv-25-task-long-context\",\n\
         \x20 \"swa_window_tokens\": {EXT},\n\
         \x20 \"effort\": {:.2},\n\
         \x20 \"max_new\": {},\n\
         \x20 \"total_wall_sec\": {:.2},\n",
        opts.effort, opts.max_new, total_wall_s
    ));
    j.push_str(&format!(
        "  \"overall\": {{\n\
         \x20   \"total_tasks\": {n_total},\n\
         \x20   \"fp16_pass\": {fp16_pass},\n\
         \x20   \"fp16_pct\": {:.2},\n\
         \x20   \"ikv_k3v2_pass\": {k3v2_pass},\n\
         \x20   \"ikv_k3v2_pct\": {:.2},\n\
         \x20   \"sparse_256k_evaluated\": {sparse_avail},\n\
         \x20   \"sparse_256k_pass\": {sparse_pass},\n\
         \x20   \"sparse_256k_pct\": {:.2},\n\
         \x20   \"ikv_kv4_evaluated\": {kv4_avail},\n\
         \x20   \"ikv_kv4_pass\": {kv4_pass}\n\
         \x20 }},\n",
        100.0 * fp16_pass as f64 / n_total.max(1) as f64,
        100.0 * k3v2_pass as f64 / n_total.max(1) as f64,
        if sparse_avail > 0 {
            100.0 * sparse_pass as f64 / sparse_avail as f64
        } else {
            0.0
        }
    ));

    // Categories
    j.push_str("  \"categories\": [\n");
    for (ci, &cat) in Category::ALL.iter().enumerate() {
        let items: Vec<&TaskReport> = reports.iter().filter(|r| r.category == cat).collect();
        let n = items.len();
        let p_fp16 = items.iter().filter(|r| r.fp16.passed).count();
        let p_k3v2 = items.iter().filter(|r| r.ikv_k3v2.passed).count();
        let p_sp = items
            .iter()
            .filter(|r| r.sparse_256k.as_ref().is_some_and(|m| m.passed))
            .count();
        let p_kv4 = items
            .iter()
            .filter(|r| r.ikv_kv4.as_ref().is_some_and(|m| m.passed))
            .count();
        let comma = if ci + 1 < Category::ALL.len() { "," } else { "" };
        j.push_str(&format!(
            "    {{\"name\": {}, \"total\": {n}, \"fp16_pass\": {p_fp16}, \"ikv_k3v2_pass\": {p_k3v2}, \"sparse_256k_pass\": {p_sp}, \"ikv_kv4_pass\": {p_kv4}}}{comma}\n",
            json_esc(cat.name())
        ));
    }
    j.push_str("  ],\n");

    // Suites
    j.push_str("  \"suites\": [\n");
    for (si, s) in suites.iter().enumerate() {
        let raw_ttft = s.raw_prefill_ms + s.raw_mean_q_ms;
        let k3v2_ttft = s.k3v2_open_ms + s.k3v2_sys_ms + s.k3v2_stitch_ms + s.k3v2_mean_q_ms;
        let speedup = raw_ttft / k3v2_ttft.max(0.05);
        let compr = s.raw_fp16_bytes as f64 / s.k3v2_disk_bytes.max(1) as f64;
        let comma = if si + 1 < suites.len() { "," } else { "" };
        j.push_str(&format!(
            "    {{\n\
             \x20     \"name\": {}, \"n_files\": {}, \"n_tasks\": {}, \"sys_tokens\": {}, \"files_tokens\": {}, \"base_tokens\": {},\n\
             \x20     \"n_far_pages\": {}, \"sparse_top_k\": {}, \"sparse_active_pct\": {:.2},\n\
             \x20     \"raw_fp16_bytes\": {}, \"k3v2_disk_bytes\": {}, \"k3v2_compression_x\": {:.2}, \"k3v2_pack_ms\": {:.1},\n\
             \x20     \"raw_prefill_ms\": {:.1}, \"raw_mean_q_ms\": {:.1}, \"raw_ttft_ms\": {:.1},\n\
             \x20     \"k3v2_open_ms\": {:.1}, \"k3v2_sys_ms\": {:.1}, \"k3v2_stitch_ms\": {:.1}, \"k3v2_mean_q_ms\": {:.1}, \"k3v2_ttft_ms\": {:.1},\n\
             \x20     \"k3v2_ttft_speedup_x\": {:.2}, \"k3v2_swa_skipped\": {}, \"kv4_disk_bytes\": {}, \"kv4_ttft_ms\": {:.1}\n\
             \x20   }}{comma}\n",
            json_esc(&s.name),
            s.n_files,
            s.n_tasks,
            s.sys_tokens,
            s.files_tokens,
            s.base_tokens,
            s.n_far_pages,
            s.sparse_top_k,
            100.0 * s.sparse_top_k as f64 / s.n_far_pages.max(1) as f64,
            s.raw_fp16_bytes,
            s.k3v2_disk_bytes,
            compr,
            s.k3v2_pack_ms,
            s.raw_prefill_ms,
            s.raw_mean_q_ms,
            raw_ttft,
            s.k3v2_open_ms,
            s.k3v2_sys_ms,
            s.k3v2_stitch_ms,
            s.k3v2_mean_q_ms,
            k3v2_ttft,
            speedup,
            s.k3v2_swa_skipped,
            s.kv4_disk_bytes,
            s.kv4_ttft_ms
        ));
    }
    j.push_str("  ],\n");

    // Tasks
    j.push_str("  \"tasks\": [\n");
    for (ti, r) in reports.iter().enumerate() {
        let sp_pass = r
            .sparse_256k
            .as_ref()
            .map(|m| if m.passed { "true" } else { "false" })
            .unwrap_or("null");
        let sp_ans = r
            .sparse_256k
            .as_ref()
            .map(|m| json_esc(&snippet(&m.answer, 140)))
            .unwrap_or_else(|| "null".to_string());
        let kv4_pass = r
            .ikv_kv4
            .as_ref()
            .map(|m| if m.passed { "true" } else { "false" })
            .unwrap_or("null");
        let comma = if ti + 1 < reports.len() { "," } else { "" };
        j.push_str(&format!(
            "    {{\n\
             \x20     \"id\": {}, \"suite\": {}, \"category\": {}, \"min_dist_tok\": {}, \"max_dist_tok\": {},\n\
             \x20     \"fp16_pass\": {}, \"fp16_gen_tok\": {}, \"fp16_answer\": {}, \"fp16_think_chars\": {},\n\
             \x20     \"ikv_k3v2_pass\": {}, \"ikv_k3v2_gen_tok\": {}, \"ikv_k3v2_answer\": {},\n\
             \x20     \"sparse_256k_pass\": {sp_pass}, \"sparse_256k_answer\": {sp_ans}, \"ikv_kv4_pass\": {kv4_pass}\n\
             \x20   }}{comma}\n",
            json_esc(&r.id),
            json_esc(&r.suite),
            json_esc(r.category.name()),
            r.min_dist_tok,
            r.max_dist_tok,
            r.fp16.passed,
            r.fp16.gen_tokens,
            json_esc(&snippet(&r.fp16.answer, 140)),
            r.fp16.thinking_chars,
            r.ikv_k3v2.passed,
            r.ikv_k3v2.gen_tokens,
            json_esc(&snippet(&r.ikv_k3v2.answer, 140)),
        ));
    }
    j.push_str("  ]\n}\n");

    std::fs::write(path, j).map_err(|e| format!("write JSON {path}: {e}"))
}

// =============================================================================
// Public Entry Point: `run_task_bench`
// =============================================================================

pub fn run_task_bench(eng: &Engine, tk: &Tokenizer, opts: &TaskBenchOpts) {
    if eng.kv8 || eng.tier_on() {
        eprintln!("[task-bench] error: requires exact FP16 in-memory KV cache (disable --kv8 and --kv-disk)");
        return;
    }

    let t_all = Instant::now();
    let mut tmp = TempFileGuard::new();

    println!("==========================================================================================================");
    println!("  INKLING-2-MINI 25-TASK LONG-CONTEXT GRADED BENCHMARK SUITE (STRICTLY OUTSIDE 1,024-TOK SWA WINDOW)");
    println!(
        "  Modes: FP16 Raw Prefill | IKV-K3V2 Multi-File Blind Stitch (seam=0) | Kv256k-Sparse (WHT-K3V2+DC+WHT2-sk+TierSWA){}",
        if opts.with_kv4 { " | IKV-KV4 (seam=0)" } else { "" }
    );
    println!(
        "  Decode: greedy (temp=0.0) | effort={} | max_new={} | ctx={} | JSON -> {}",
        format_effort_str(opts.effort),
        opts.max_new,
        eng.max_ctx,
        opts.json_out
    );
    println!("==========================================================================================================");

    // Build Suite A (4 real unmodified inkling-engine source files) & Suite B (3 RULER multi-file logs)
    let suite_a_files = match build_suite_a_files(tk) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("[task-bench] failed to load Suite A real codebase files: {e}");
            std::process::exit(1);
        }
    };
    let suite_b_files = build_suite_b_files(tk);

    let mut all_suites: Vec<SuiteMetrics> = Vec::with_capacity(2);
    let mut all_reports: Vec<TaskReport> = Vec::with_capacity(25);

    match run_suite(
        eng,
        tk,
        "A+C (Real Codebase)",
        "Rust source files from inkling-engine",
        &suite_a_files,
        SUITE_A_TASKS,
        opts,
        &mut tmp,
    ) {
        Ok((m, reps)) => {
            all_suites.push(m);
            all_reports.extend(reps);
        }
        Err(e) => {
            eprintln!("[task-bench] Suite A+C failed: {e}");
            std::process::exit(1);
        }
    }

    match run_suite(
        eng,
        tk,
        "B (RULER Multi-File)",
        "three cluster operational log files",
        &suite_b_files,
        SUITE_B_TASKS,
        opts,
        &mut tmp,
    ) {
        Ok((m, reps)) => {
            all_suites.push(m);
            all_reports.extend(reps);
        }
        Err(e) => {
            eprintln!("[task-bench] Suite B failed: {e}");
            std::process::exit(1);
        }
    }

    let total_wall_s = t_all.elapsed().as_secs_f64();

    // =========================================================================
    // FINAL REPORT 1: Detailed 25-Task Table
    // =========================================================================
    println!("\n==========================================================================================================");
    println!("  [1/3] PER-TASK GRADED RESULTS (ALL 25 TASKS STRICTLY OUTSIDE THE 1,024-TOKEN SLIDING WINDOW)");
    println!("==========================================================================================================");
    if opts.with_kv4 {
        println!(
            "  {:<5} | {:<18} | {:>13} | {:>4} | {:>8} | {:>11} | {:>7} | {}",
            "ID", "Category", "Fact Dist", "FP16", "IKV-K3V2", "Sparse-TopK", "IKV-KV4", "IKV-K3V2 Answer Snippet"
        );
        println!("  {}", "-".repeat(122));
    } else {
        println!(
            "  {:<5} | {:<18} | {:>13} | {:>4} | {:>8} | {:>11} | {}",
            "ID", "Category", "Fact Dist", "FP16", "IKV-K3V2", "Sparse-TopK", "IKV-K3V2 Answer Snippet"
        );
        println!("  {}", "-".repeat(112));
    }

    for r in &all_reports {
        let dist_s = if r.min_dist_tok == r.max_dist_tok {
            format!("{:>6} tok", r.min_dist_tok)
        } else {
            format!("{}-{}t", r.min_dist_tok, r.max_dist_tok)
        };
        let sp_s = match &r.sparse_256k {
            Some(m) => if m.passed { "PASS" } else { "FAIL" },
            None => "N/A",
        };
        if opts.with_kv4 {
            let kv4_s = match &r.ikv_kv4 {
                Some(m) => if m.passed { "PASS" } else { "FAIL" },
                None => "N/A",
            };
            println!(
                "  {:<5} | {:<18} | {:>13} | {:>4} | {:>8} | {:>11} | {:>7} | {}",
                r.id,
                r.category.name(),
                dist_s,
                if r.fp16.passed { "PASS" } else { "FAIL" },
                if r.ikv_k3v2.passed { "PASS" } else { "FAIL" },
                sp_s,
                kv4_s,
                snippet(&r.ikv_k3v2.answer, 44)
            );
        } else {
            println!(
                "  {:<5} | {:<18} | {:>13} | {:>4} | {:>8} | {:>11} | {}",
                r.id,
                r.category.name(),
                dist_s,
                if r.fp16.passed { "PASS" } else { "FAIL" },
                if r.ikv_k3v2.passed { "PASS" } else { "FAIL" },
                sp_s,
                snippet(&r.ikv_k3v2.answer, 46)
            );
        }
    }

    // =========================================================================
    // FINAL REPORT 2: Category Summary Scorecard
    // =========================================================================
    println!("\n==========================================================================================================");
    println!("  [2/3] CATEGORY ACCURACY SCORECARD");
    println!("==========================================================================================================");
    if opts.with_kv4 {
        println!(
            "  {:<22} | {:>13} | {:>13} | {:>13} | {:>13}",
            "Category", "FP16 Raw", "IKV-K3V2 (s=0)", "Kv256k-Sparse", "IKV-KV4 (s=0)"
        );
        println!("  {}", "-".repeat(86));
    } else {
        println!(
            "  {:<22} | {:>13} | {:>14} | {:>14}",
            "Category", "FP16 Raw", "IKV-K3V2 (s=0)", "Kv256k-Sparse"
        );
        println!("  {}", "-".repeat(72));
    }

    let fmt_score = |p: usize, n: usize| -> String {
        format!("{p:>2}/{n:<2} ({:>5.1}%)", 100.0 * p as f64 / n.max(1) as f64)
    };

    for &cat in &Category::ALL {
        let items: Vec<&TaskReport> = all_reports.iter().filter(|r| r.category == cat).collect();
        let n = items.len();
        let p_fp16 = items.iter().filter(|r| r.fp16.passed).count();
        let p_k3v2 = items.iter().filter(|r| r.ikv_k3v2.passed).count();
        let sp_n = items.iter().filter(|r| r.sparse_256k.is_some()).count();
        let p_sp = items
            .iter()
            .filter(|r| r.sparse_256k.as_ref().is_some_and(|m| m.passed))
            .count();
        let sp_str = if sp_n > 0 { fmt_score(p_sp, sp_n) } else { "N/A".to_string() };
        if opts.with_kv4 {
            let p_kv4 = items
                .iter()
                .filter(|r| r.ikv_kv4.as_ref().is_some_and(|m| m.passed))
                .count();
            println!(
                "  {:<22} | {:>13} | {:>13} | {:>13} | {:>13}",
                cat.name(),
                fmt_score(p_fp16, n),
                fmt_score(p_k3v2, n),
                sp_str,
                fmt_score(p_kv4, n)
            );
        } else {
            println!(
                "  {:<22} | {:>13} | {:>14} | {:>14}",
                cat.name(),
                fmt_score(p_fp16, n),
                fmt_score(p_k3v2, n),
                sp_str
            );
        }
    }

    let n_all = all_reports.len();
    let tot_fp16 = all_reports.iter().filter(|r| r.fp16.passed).count();
    let tot_k3v2 = all_reports.iter().filter(|r| r.ikv_k3v2.passed).count();
    let tot_sp_n = all_reports.iter().filter(|r| r.sparse_256k.is_some()).count();
    let tot_sp = all_reports
        .iter()
        .filter(|r| r.sparse_256k.as_ref().is_some_and(|m| m.passed))
        .count();
    let tot_sp_str = if tot_sp_n > 0 {
        fmt_score(tot_sp, tot_sp_n)
    } else {
        "N/A".to_string()
    };
    if opts.with_kv4 {
        let tot_kv4 = all_reports
            .iter()
            .filter(|r| r.ikv_kv4.as_ref().is_some_and(|m| m.passed))
            .count();
        println!("  {}", "-".repeat(86));
        println!(
            "  {:<22} | {:>13} | {:>13} | {:>13} | {:>13}",
            "OVERALL (25 TASKS)",
            fmt_score(tot_fp16, n_all),
            fmt_score(tot_k3v2, n_all),
            tot_sp_str,
            fmt_score(tot_kv4, n_all)
        );
    } else {
        println!("  {}", "-".repeat(72));
        println!(
            "  {:<22} | {:>13} | {:>14} | {:>14}",
            "OVERALL (25 TASKS)",
            fmt_score(tot_fp16, n_all),
            fmt_score(tot_k3v2, n_all),
            tot_sp_str
        );
    }

    // =========================================================================
    // FINAL REPORT 3: Exact TTFT, Speedup, Compression & Sparse Footprint
    // =========================================================================
    println!("\n==========================================================================================================");
    println!("  [3/3] EXACT TTFT, SPEEDUP & DISK FOOTPRINT COMPARISON");
    println!("==========================================================================================================");
    println!(
        "  {:<22} | {:>9} | {:>10} | {:>11} | {:>8} | {:>15} | {:>14}",
        "Suite", "Context", "Raw TTFT", "IKV-K3V2", "Speedup", "Disk (vs FP16)", "Sparse Top-K"
    );
    println!("  {}", "-".repeat(106));
    for s in &all_suites {
        let raw_ttft = s.raw_prefill_ms + s.raw_mean_q_ms;
        let k3v2_ttft = s.k3v2_open_ms + s.k3v2_sys_ms + s.k3v2_stitch_ms + s.k3v2_mean_q_ms;
        let speedup = raw_ttft / k3v2_ttft.max(0.05);
        let compr = s.raw_fp16_bytes as f64 / s.k3v2_disk_bytes.max(1) as f64;
        println!(
            "  {:<22} | {:>7} t | {:>7.1} ms | {:>8.1} ms | {:>6.1}x | {:>6.1}M ({:.2}x) | {:>2}/{:<3} ({:>4.1}%)",
            s.name,
            s.base_tokens,
            raw_ttft,
            k3v2_ttft,
            speedup,
            s.k3v2_disk_bytes as f64 / 1048576.0,
            compr,
            s.sparse_top_k,
            s.n_far_pages,
            100.0 * s.sparse_top_k as f64 / s.n_far_pages.max(1) as f64
        );
    }

    if let Err(e) = write_json_report(&opts.json_out, opts, &all_suites, &all_reports, total_wall_s) {
        eprintln!("\n[task-bench] WARNING: failed to write JSON report: {e}");
    } else {
        println!("\n[task-bench] JSON summary written to {}", opts.json_out);
    }
    println!(
        "[task-bench] Completed all {n_all} tasks in {:.1}s | final phys_footprint {:.2} GiB | temporary /tmp/inkling_tb_*.ikv files cleaned up.",
        total_wall_s,
        proc_phys_footprint_bytes() as f64 / (1u64 << 30) as f64
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_all_suite_a_anchors_exist_and_are_far_from_eof() {
        let names = ["gguf.rs", "metal.rs", "session.rs", "persona.rs", "tokenizer.rs"];
        let docs: Vec<String> = names
            .iter()
            .map(|n| {
                let src = read_real_engine_source(n).expect("read real engine source");
                format!("// === FILE: {n} ===\n{src}\n\n")
            })
            .collect();
        let total_bytes: usize = docs.iter().map(|d| d.len()).sum();
        let mut starts = Vec::new();
        let mut cur = 0usize;
        for d in &docs {
            starts.push(cur);
            cur += d.len();
        }
        assert_eq!(SUITE_A_TASKS.len(), 15);
        assert_eq!(SUITE_B_TASKS.len(), 10);
        for t in SUITE_A_TASKS {
            for &(fi, needle) in t.anchors {
                let off = docs[fi].find(needle).unwrap_or_else(|| {
                    panic!("Suite A task {} anchor {:?} missing in {}", t.id, needle, names[fi])
                });
                let bytes_to_eof = total_bytes - (starts[fi] + off);
                assert!(
                    bytes_to_eof >= 8000,
                    "Suite A task {} anchor {:?} only {} bytes from EOF (too close to 1024-tok SWA window!)",
                    t.id,
                    needle,
                    bytes_to_eof
                );
            }
        }
    }

    #[test]
    fn verify_word_boundary_grader_precision() {
        // Must NOT false-positive "2" inside "210", "12" inside "128", or "8" inside "185"
        assert!(!grade_answer("210 and 256", &[CheckRule::Word(&["2"])]).0);
        assert!(!grade_answer("128 and 125", &[CheckRule::Word(&["12"])]).0);
        assert!(!grade_answer("185 and 38", &[CheckRule::Word(&["8"])]).0);
        assert!(grade_answer("T_Q4_K = 12, returns (144, 256).", SUITE_A_TASKS[0].rules).0);
        assert!(grade_answer("MTLMathMode::Fast, MTLLanguageVersion::Version4_0, MTLDispatchType::Concurrent", SUITE_A_TASKS[1].rules).0);
        assert!(grade_answer("Maximum 2 in-flight command buffers; calls eng.release_batch().", SUITE_A_TASKS[2].rules).0);
        assert!(grade_answer("Magic b\"ILOR0001\", data_start = 12 + hlen, max linear rank 16, max MoE rank 8.", SUITE_A_TASKS[3].rules).0);
        assert!(grade_answer("0 = attn, 1 = mlp, 2 = global (attn_res/msg_query); byte offset field is pb_off.", SUITE_A_TASKS[4].rules).0);
        assert!(grade_answer("16384 bytes, Gpu::buffer_nocopy with MTLResourceOptions::StorageModeShared", SUITE_A_TASKS[5].rules).0);
        assert!(grade_answer("Q6_K type ID is 14 with (210, 256); default linear_scale and moe_scale are 2.0.", SUITE_A_TASKS[6].rules).0);
        assert!(grade_answer("Enc::dispatch_indirect, called by PersonaHook::encode_moe_gu_pf_lora on eng.act_buf().", SUITE_A_TASKS[7].rules).0);
        assert!(grade_answer("Session::resume; requires bkey == pcache.blend_key, !pcache.toks.is_empty(), toks.len() > pcache.toks.len(), and toks.starts_with(&pcache.toks).", SUITE_A_TASKS[8].rules).0);
        assert!(grade_answer("self.ne[0] / be * bs using type_block; commandBufferWithUnretainedReferences; tier_leave.", SUITE_A_TASKS[9].rules).0);
        assert!(grade_answer("Default align 32, data_off = (r.p as u64).div_ceil(align) * align, then t.file_off += data_off.", SUITE_A_TASKS[10].rules).0);
        assert!(grade_answer("Uses RefCell<HashMap<String, Pso>> for interior mutability; passes None deallocator because memory is externally owned/mmapped and freed by Drop/munmap.", SUITE_A_TASKS[11].rules).0);
        assert!(grade_answer("Holds a sampled token not yet fed through the model so the next prefill prepends pending.take(); on stop, cb2 calls waitUntilCompleted, sets n_past = p2 + 1 and pending = None.", SUITE_A_TASKS[12].rules).0);
        assert!(grade_answer("mix in [0.0, 1.0], strength in [0.0, 3.0]; w0 = strength * (1.0 - mix), w1 = strength * mix; Attention uses kind 0, Mlp uses kind 1, kind 2 gets (0.0, 0.0).", SUITE_A_TASKS[13].rules).0);
        assert!(grade_answer("Inserts zero-width space \\u{200b} after '<'; returns 403 Forbidden.", SUITE_A_TASKS[14].rules).0);
        assert!(grade_answer("FINAL_CYGNUS_KEY resolves to TITAN-KESTREL-841.", SUITE_B_TASKS[0].rules).0);
        assert!(grade_answer("ACTIVE_BOREAL_TOKEN = COBALT-FJORD-293", SUITE_B_TASKS[1].rules).0);
        assert!(grade_answer("DEPLOY_CERT_TAG = QUARTZ-VORTEX-617", SUITE_B_TASKS[2].rules).0);
        assert!(grade_answer("ROLLBACK_IMAGE_ID = AMBER-PRISM-509", SUITE_B_TASKS[3].rules).0);
        assert!(grade_answer("EPOCH_MASTER_SEED = ONYX-SUMMIT-734", SUITE_B_TASKS[4].rules).0);
        assert!(grade_answer("NODE-A47, NODE-C19, NODE-F82, NODE-K53", SUITE_B_TASKS[5].rules).0);
        assert!(grade_answer("radix-router has the highest p99_ms of 318 ms.", SUITE_B_TASKS[6].rules).0);
        assert!(grade_answer("125 + 240 + 185 = 550 gpu_units.", SUITE_B_TASKS[7].rules).0);
        assert!(grade_answer("EU-WEST-4: 19420, US-EAST-7: 24815, AP-SOUTH-2: 31608.", SUITE_B_TASKS[8].rules).0);
        assert!(grade_answer("Dr. Nadia Kowalski, v4.19.7-rc3, 9F4C-E208", SUITE_B_TASKS[9].rules).0);
        // Empty answer must always FAIL
        assert!(!grade_answer("", SUITE_B_TASKS[0].rules).0);
    }
}
