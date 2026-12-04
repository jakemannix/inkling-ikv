mod harness;
mod ikv;
mod pack_list;
mod read_sparse;
mod task_bench;

use inkling::engine::Engine;
use inkling::loopcd::{LoopCdCfg, LoopCdMode};
use inkling::models;
use inkling::tokenizer::Tokenizer;

pub const DEFAULT_KV_BITS: u32 = 4;
const DEFAULT_SERVE_HOST: &str = "127.0.0.1";
const DEFAULT_SERVE_PORT: u16 = 8080;

const USAGE: &str = "inkling-ikv - pre-compiled .ikv KV-cache cartridges, coding-agent TUI & OpenAI API server for Inkling 2 Mini

usage:
  inkling-ikv pack-list -i <newline-separated-relative-paths> --dir <workspace> --shadow <cache> [--kv-bits 3|4|16]
  inkling-ikv tui [--fast|--slow] [--dir PATH] [--shadow PATH] [--sparse|--dense] [--effort 0.1] [--temp 1.0] [--notools] [--no-ikv] [--no-slice-ikv] [--sandbox|--no-sandbox] [--strict-edits-only] [--no-shadow] [--plain] [-m MODEL] [-c 262144] [-n 8192]
  inkling-ikv harness [same options as tui]
  inkling-ikv serve [--fast|--slow] [--port 8080] [--host 127.0.0.1] [--dir PATH] [--shadow PATH] [--sparse|--dense] [--effort 0.1] [--no-ikv] [--no-shadow] [-c 262144] [-m MODEL]
  inkling-ikv api [alias for `serve`]
  inkling-ikv download [--slow]
  inkling-ikv pack -i <file_or_dir> -o <out.ikv> [--kv-bits 4|3|16|43|42|32] [-m MODEL] [-c CTX]
  inkling-ikv read --ikv <a.ikv,b.ikv,...> -p <question> [--system TEXT] [--seam 0] [-n 512] [--temp 0] [-m MODEL] [-c CTX]
  inkling-ikv read --sparse --ikv <a.ikv,...> -p <question> [-c 262144] [--top-k 0] [--pool-bits 3|4] [-n 512]   (Kv256k-Sparse pool, greedy)
  inkling-ikv inspect <file.ikv> [more.ikv...]
  inkling-ikv check [-n 32] [-m MODEL] [-c 8192]
  inkling-ikv task-bench [-n 256] [--top-k 0] [--effort 0.0] [--json PATH] [--with-kv4] [-m MODEL] [-c 36864]

commands:
  tui         launch interactive coding-agent TUI harness with live .shadow-ikv/ idle compiler (--fast ON by default)
  harness     alias for `tui`
  serve       launch local OpenAI-compatible HTTP API (http://127.0.0.1:8080/v1 -> /v1/models, /v1/chat/completions; --fast ON by default)
  api         alias for `serve`
  download    pre-download Inkling-2-Mini-Q4_K_M.gguf (16.3 GiB) & mtp.safetensors (606 MiB) into ~/.inkling/models/
  setup       alias for `download`
  pack        pre-compile a file or directory into a 4 KiB-aligned .ikv KV cartridge
  read        mount & stitch one or more .ikv cartridges and answer a question immediately
  inspect     inspect .ikv header metadata, sections & compression stats (< 1 ms, no model needed)
  check       run GPU roundtrip parity & 3-file multi-cartridge stitching verification
  task-bench  run the 25-task long-context graded benchmark (FP16 Raw vs IKV-K3V2 vs Kv256k-Sparse)

models (auto-downloaded on first run into ~/.inkling/models/ or $INKLING_MODELS_DIR):
  Base GGUF:  Inkling-2-Mini-Q4_K_M.gguf  (16.3 GiB; also auto-detected in LM Studio cache & ./models/)
  DSpark MTP: mtp.safetensors             (606 MiB; required for --fast/--spec, auto-downloaded on first run)
  L17 vector: built into the binary       (override with --think-compress-dir PATH or models/think_effort_l17.f32)
  Env vars:   INKLING_MODELS_DIR=<dir>    custom model folder | INKLING_NO_AUTO_DOWNLOAD=1 disable auto-download

options:
  --fast                 flagship faster interp'd preset (DEFAULT ON for tui/harness/serve/api):
                         DSpark + --turbo ws3p + --think-compress 5.0 --think-compress-coda
  --slow, --no-fast      disable --fast and run the unmodified exact 3-pass lossless Inkling 2 Mini baseline
  -i, --in PATH          input file or directory (pack), or .ikv path (inspect)
  -o, --out PATH         output .ikv cartridge path (pack)
  --dir PATH             workspace root directory for tui/harness/serve (default: .)
  --shadow PATH          shadow .ikv directory for tui/harness/serve (default: <dir>/.shadow-ikv)
  --host ADDR            bind host for serve (default: 127.0.0.1)
  --port PORT            bind port for serve (default: 8080)
  --notools              read-only mode: allow ONLY list_files and read_file (no search/edit/write/delete/shell)
  --no-ikv               disable all .ikv caching, background packing & mounting (raw text prefill only)
  --no-slice-ikv         disable .ikv range-slicing for sed/head/tail/cat & large ranged read_file (keep whole-file .ikv)
  --sandbox              run shell commands in macOS Seatbelt jail (workdir-only, no-net; default ON on macOS)
  --no-sandbox           disable OS sandbox & require interactive approval for shell commands
  --strict-edits-only    prompt for read_file/list_files/search_files & delete_file too (tui/harness)
  --no-shadow            disable idle background .shadow-ikv/ compilation (tui/harness/serve)
  --plain                use line-based non-TUI REPL fallback (tui/harness)
  --kv-bits 4|3|16|43|42|32  on-disk .ikv KV codec: 4 = WHT_KV4 (default, 3.9x), 43 = WHT_DELTA43 (4.4x), 42 = WHT_DELTA42 (5.1x), 32 = WHT_DELTA32 (6.1x), 3 = WHT_K3V2 (6.1x), 16 = exact FP16
  --pool-bits 4|3        in-RAM Kv256k-Sparse pool codec: 4 = WHT_KV4 (default, prevents K3V2 double-quant!), 3 = WHT_K3V2
  --ikv PATH[,PATH...]   comma-separated (or repeatable) .ikv cartridges to mount & stitch (read)
  -p, --prompt TEXT      question / prompt suffix (read)
  -f, --file PATH        read prompt text from a file (read)
  --system TEXT          optional system prompt prefilled before mounted cartridges (read)
  --seam N               boundary tokens recomputed per file seam (default 0)
  -n N                   max new tokens (read: 512; check: 32; task-bench: 256; tui: 8192)
  --temp T               sampling temperature (tui: default 1.0 = Inkling preferred; read: default 0 = greedy)
  --top-p P              nucleus sampling top-p for tui (default 0.95)
  --greedy               same as --temp 0
  --sparse               use Kv256k-Sparse backend (default in tui/serve: 256K ctx, WHT-KV4 + WHT-2bit-sketch + Tiered-SWA)
  --dense                use legacy Dense FP16 KV backend in tui/serve (32K default ctx)
  --spec                 enable lossless DSpark + .ikv-SAM speculative decoding (overrides --fast turbo preset)
  --dspark PATH          path to DSpark mtp.safetensors drafter for tui/serve (implies --spec)
  --spec-k N             speculative draft tokens per step: 0 = M5 Pro cost-aware auto (default), 1..=7 = fixed
  --turbo MODE           Turbo / LoopCD Weight-Space preset: lossless | clean | ws-clean | ws3p | ws3p-lcd | ws2p | ws2p-exact | safe | balanced | fast | max (implies --spec)
  --ws-patch PATH        opt-in LoopCD-calibrated weight-space .ipatch sidecar (implies --spec)
  --n-pass N             decode loop pass override (1..=3; default 3 or preset)
  --loop-cd MODE         opt-in LoopCD (Loop-wise Contrastive Decoding): off | hidden | logits | adaptive (default off)
  --loop-cd-omega F      LoopCD contrast strength omega / omega_max (default 0.5)
  --loop-cd-alpha F      LoopCD Adaptive Plausibility Constraint alpha in [0,1) (default 0.0; 0.1 = APC)
  --loop-cd-pass N       LoopCD reference (weak) recurrent loop pass 0..N_PASS-2 (default 0 = Pass 1 of 3)
  --loop-cd-no-coda      skip 6-layer coda readout for z_ref in logits/adaptive mode (faster direct-head contrast)
  --think-compress F     Mechanistic Thinking-Only L17 compression scale (0.0 = off; default 5.0 under --fast, 0.000% outside thinking!)
  --think-compress-dir P path to [2304] F32 L17 steering vector (default models/think_effort_l17.f32)
  --think-compress-coda  inject L17 steering at Pass-2 -> Coda only instead of all recurrent passes (default ON under --fast)
  --think-exp-bias F     opt-in 0.00 ms top-32 Effort-Expert exp_bias scale (0.0 = off; L06..23 decode only)
  --think-exp-bias-path P path to [24x128] F32 exp_bias delta (default models/think_eff_exp_bias.f32)
  --top-k N              Kv256k-Sparse top-K retrieved far pages (task-bench: 0 = auto ~12.5%; tui/serve: 0 = auto [128@64-tok / 64@128-tok])
  --effort F             thinking effort level (task-bench: 0.0; tui/harness/serve: 0.1)
  --json PATH            JSON report path for task-bench (default /tmp/inkling_task_bench_results.json)
  --with-kv4             also evaluate WHT-KV4 .ikv mode in task-bench
  -m, --model PATH       GGUF model file (default: LM Studio's Inkling-2-Mini Q4_K_M)
  -c, --ctx N            context length (default 16384; check: 8192; tui/serve: 262144 sparse / 32768 dense; task-bench: 36864)
  -h, --help             show this help message
  -V, --version          print version";

struct Opts {
    model: String,
    model_set: bool,
    ctx: usize,
    ctx_set: bool,
    in_path: String,
    out_path: String,
    kv_bits: u32,
    pool_bits: u32,
    ikv_files: Vec<String>,
    prompt: String,
    prompt_set: bool,
    system: String,
    seam: usize,
    n: usize,
    n_set: bool,
    temp: f32,
    temp_set: bool,
    top_p: f32,
    top_k: usize,
    effort: f32,
    effort_set: bool,
    json_out: String,
    with_kv4: bool,
    dir: String,
    shadow_dir: Option<String>,
    host: String,
    port: u16,
    strict_edits_only: bool,
    sandbox: bool,
    no_tools: bool,
    no_ikv: bool,
    no_slice_ikv: bool,
    no_shadow: bool,
    plain: bool,
    sparse: bool,
    sparse_read: bool,
    fast: bool,
    spec_explicit: bool,
    dspark_path: Option<String>,
    dspark_set: bool,
    spec_k: usize,
    turbo: String,
    ws_patch: Option<String>,
    n_pass: usize,
    loopcd: LoopCdCfg,
    think_compress: f32,
    think_compress_set: bool,
    think_compress_dir: Option<String>,
    think_compress_coda: bool,
    think_exp_bias: f32,
    think_exp_bias_path: Option<String>,
    positional: Vec<String>,
}

fn default_dspark_placeholder() -> String {
    models::find_default_dspark()
        .unwrap_or_else(|| models::canonical_models_dir().join(models::DSPARK_MTP_NAME))
        .to_string_lossy()
        .to_string()
}

/// Apply the `--fast` preset (default ON for `tui`/`harness`/`serve`/`api`; negated by `--slow`)
/// while honoring any explicit `--spec` / `--dspark` / `--turbo` / `--ws-patch` / `--n-pass` or
/// `--think-compress` overrides passed by the user.
fn apply_fast_defaults(o: &mut Opts) {
    if !o.fast {
        return;
    }
    if !o.spec_explicit {
        o.dspark_path = Some(default_dspark_placeholder());
        o.turbo = "ws3p".to_string();
    }
    if !o.think_compress_set {
        o.think_compress = 5.0;
        o.think_compress_coda = true;
    }
}

fn ensure_model_for_run(o: &Opts) -> String {
    let explicit = if o.model_set {
        Some(o.model.as_str())
    } else {
        None
    };
    models::ensure_base_model(explicit).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1);
    })
}

fn ensure_dspark_for_run(o: &Opts) -> Option<String> {
    let raw = o.dspark_path.as_deref()?;
    let explicit = if o.dspark_set { Some(raw) } else { None };
    match models::ensure_dspark_model(explicit) {
        Ok(p) => Some(p),
        Err(e) if o.dspark_set => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!("[spec] warning: {e}; continuing without speculative decoding");
            None
        }
    }
}

fn parse_from<I: IntoIterator<Item = String>>(iter: I) -> Result<(String, Opts), String> {
    let mut args = iter.into_iter();
    let cmd = args.next().unwrap_or_else(|| "help".into());

    let mut o = Opts {
        model: String::new(),
        model_set: false,
        ctx: 16384,
        ctx_set: false,
        in_path: String::new(),
        out_path: String::new(),
        kv_bits: DEFAULT_KV_BITS,
        pool_bits: 4,
        ikv_files: Vec::new(),
        prompt: String::new(),
        prompt_set: false,
        system: String::new(),
        seam: 0,
        n: 512,
        n_set: false,
        temp: 0.0,
        temp_set: false,
        top_p: harness::INKLING_DEFAULT_TOP_P,
        top_k: 0,
        effort: 0.0,
        effort_set: false,
        json_out: "/tmp/inkling_task_bench_results.json".to_string(),
        with_kv4: false,
        dir: ".".to_string(),
        shadow_dir: None,
        host: DEFAULT_SERVE_HOST.to_string(),
        port: DEFAULT_SERVE_PORT,
        strict_edits_only: false,
        sandbox: harness::sandbox::sandbox_exec_available(),
        no_tools: false,
        no_ikv: false,
        no_slice_ikv: false,
        no_shadow: false,
        plain: false,
        sparse: true,
        sparse_read: false,
        fast: true,
        spec_explicit: false,
        dspark_path: None,
        dspark_set: false,
        spec_k: 0,
        turbo: String::new(),
        ws_patch: None,
        n_pass: 0,
        loopcd: LoopCdCfg::off(),
        think_compress: 0.0,
        think_compress_set: false,
        think_compress_dir: None,
        think_compress_coda: false,
        think_exp_bias: 0.0,
        think_exp_bias_path: None,
        positional: Vec::new(),
    };

    while let Some(a) = args.next() {
        let mut val = |flag: &str| -> Result<String, String> {
            args.next()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match a.as_str() {
            "-h" | "--help" => return Ok(("help".to_string(), o)),
            "-V" | "--version" => return Ok(("version".to_string(), o)),
            "-m" | "--model" => {
                o.model = val(&a)?;
                o.model_set = true;
            }
            "-c" | "--ctx" => {
                let raw: usize = val(&a)?
                    .parse()
                    .map_err(|_| format!("invalid integer for {a}"))?;
                o.ctx = raw.max(64).div_ceil(64) * 64;
                o.ctx_set = true;
            }
            "-i" | "--in" => o.in_path = val(&a)?,
            "-o" | "--out" => o.out_path = val(&a)?,
            "--kv-bits" => {
                let v: u32 = val(&a)?
                    .parse()
                    .map_err(|_| "invalid integer for --kv-bits".to_string())?;
                if !matches!(v, 4 | 3 | 16 | 43 | 42 | 32) {
                    return Err(format!(
                        "unsupported --kv-bits {v} (expected 4, 3, 16, 43, 42, or 32)"
                    ));
                }
                o.kv_bits = v;
            }
            "--pool-bits" => {
                o.pool_bits = val(&a)?
                    .parse()
                    .map_err(|_| "invalid integer for --pool-bits".to_string())?;
            }
            "--ikv" => {
                for p in val(&a)?.split(',') {
                    let s = p.trim();
                    if !s.is_empty() {
                        o.ikv_files.push(s.to_string());
                    }
                }
            }
            "-p" | "--prompt" => {
                o.prompt = val(&a)?;
                o.prompt_set = true;
            }
            "-f" | "--file" => {
                let p = val(&a)?;
                o.prompt = std::fs::read_to_string(&p)
                    .map_err(|e| format!("read prompt file {p}: {e}"))?;
                o.prompt_set = true;
            }
            "--system" => o.system = val(&a)?,
            "--seam" | "--recompute-seam" => {
                o.seam = val(&a)?
                    .parse()
                    .map_err(|_| format!("invalid integer for {a}"))?;
            }
            "-n" => {
                o.n = val(&a)?
                    .parse()
                    .map_err(|_| "invalid integer for -n".to_string())?;
                o.n_set = true;
            }
            "--temp" => {
                o.temp = val(&a)?
                    .parse()
                    .map_err(|_| "invalid float for --temp".to_string())?;
                o.temp_set = true;
            }
            "--top-p" => {
                o.top_p = val(&a)?
                    .parse()
                    .map_err(|_| "invalid float for --top-p".to_string())?;
            }
            "--greedy" => {
                o.temp = 0.0;
                o.temp_set = true;
            }
            "--top-k" => {
                o.top_k = val(&a)?
                    .parse()
                    .map_err(|_| "invalid integer for --top-k".to_string())?;
            }
            "--effort" => {
                o.effort = val(&a)?
                    .parse()
                    .map_err(|_| "invalid float for --effort".to_string())?;
                o.effort_set = true;
            }
            "--json" => o.json_out = val(&a)?,
            "--with-kv4" => o.with_kv4 = true,
            "--dir" => o.dir = val(&a)?,
            "--shadow" => o.shadow_dir = Some(val(&a)?),
            "--host" => o.host = val(&a)?,
            "--port" => {
                o.port = val(&a)?
                    .parse()
                    .map_err(|_| "invalid port for --port".to_string())?;
            }
            "--notools" | "--no-tools" => o.no_tools = true,
            "--no-ikv" | "--noikv" => o.no_ikv = true,
            "--no-slice-ikv" | "--noslice" => o.no_slice_ikv = true,
            "--sandbox" => o.sandbox = true,
            "--no-sandbox" => o.sandbox = false,
            "--strict-edits-only" => o.strict_edits_only = true,
            "--no-shadow" => o.no_shadow = true,
            "--plain" => o.plain = true,
            "--sparse" => {
                o.sparse = true;
                o.sparse_read = true;
            }
            "--dense" => o.sparse = false,
            "--fast" => o.fast = true,
            "--slow" | "--no-fast" => o.fast = false,
            "--spec" => {
                o.dspark_path = Some(default_dspark_placeholder());
                o.dspark_set = false;
                o.spec_explicit = true;
            }
            "--dspark" => {
                o.dspark_path = Some(val(&a)?);
                o.dspark_set = true;
                o.spec_explicit = true;
            }
            "--turbo" => {
                o.turbo = val(&a)?;
                if o.dspark_path.is_none() {
                    o.dspark_path = Some(default_dspark_placeholder());
                }
                o.spec_explicit = true;
            }
            "--ws-patch" | "--wspatch" => {
                o.ws_patch = Some(val(&a)?);
                if o.dspark_path.is_none() {
                    o.dspark_path = Some(default_dspark_placeholder());
                }
                o.spec_explicit = true;
            }
            "--n-pass" | "--npass" => {
                o.n_pass = val(&a)?
                    .parse()
                    .map_err(|_| format!("invalid integer for {a}"))?;
                o.spec_explicit = true;
            }
            "--spec-k" => {
                o.spec_k = val(&a)?
                    .parse()
                    .map_err(|_| "invalid integer for --spec-k".to_string())?;
            }
            "--think-compress" => {
                o.think_compress = val(&a)?
                    .parse()
                    .map_err(|_| "invalid float for --think-compress".to_string())?;
                o.think_compress_set = true;
            }
            "--think-compress-dir" => o.think_compress_dir = Some(val(&a)?),
            "--think-compress-coda" => o.think_compress_coda = true,
            "--think-exp-bias" => {
                o.think_exp_bias = val(&a)?
                    .parse()
                    .map_err(|_| "invalid float for --think-exp-bias".to_string())?;
            }
            "--think-exp-bias-path" => o.think_exp_bias_path = Some(val(&a)?),
            "--loop-cd" | "--loopcd" => {
                let s = val(&a)?;
                o.loopcd.mode = LoopCdMode::parse(&s)?;
            }
            "--loop-cd-omega" | "--loopcd-omega" => {
                o.loopcd.omega = val(&a)?
                    .parse()
                    .map_err(|_| format!("invalid float for {a}"))?;
            }
            "--loop-cd-alpha" | "--loopcd-alpha" => {
                o.loopcd.alpha = val(&a)?
                    .parse()
                    .map_err(|_| format!("invalid float for {a}"))?;
            }
            "--loop-cd-pass" | "--loopcd-pass" => {
                o.loopcd.ref_pass = val(&a)?
                    .parse()
                    .map_err(|_| format!("invalid integer for {a}"))?;
            }
            "--loop-cd-no-coda" | "--loopcd-no-coda" => {
                o.loopcd.use_coda = false;
            }
            s if s.starts_with('-') => {
                return Err(format!("unknown option {s}\n\n{USAGE}"));
            }
            pos => o.positional.push(pos.to_string()),
        }
    }

    Ok((cmd, o))
}

fn parse() -> (String, Opts) {
    let (cmd, o) = parse_from(std::env::args().skip(1)).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(2);
    });
    if matches!(cmd.as_str(), "-h" | "--help" | "help") {
        println!("{USAGE}");
        std::process::exit(0);
    }
    if matches!(cmd.as_str(), "-V" | "--version" | "version") {
        println!("inkling-ikv {}", env!("CARGO_PKG_VERSION"));
        std::process::exit(0);
    }
    (cmd, o)
}

fn main() {
    let (cmd, mut o) = parse();
    match cmd.as_str() {
        "pack-list" => {
            if let Err(e) = pack_list::run(&o) {
                eprintln!("[pack-list] {e}");
                std::process::exit(1);
            }
        }
        "download" | "setup" => {
            let model_path = ensure_model_for_run(&o);
            println!("base model: {model_path}");
            if o.fast {
                match models::ensure_dspark_model(if o.dspark_set {
                    o.dspark_path.as_deref()
                } else {
                    None
                }) {
                    Ok(p) => println!("dspark mtp: {p}"),
                    Err(e) => {
                        eprintln!("error: {e}");
                        std::process::exit(1);
                    }
                }
            }
            println!("l17 vector: built-in (override in {}/think_effort_l17.f32)", models::canonical_models_dir().display());
        }
        "pack" => {
            let in_path = if !o.in_path.is_empty() {
                o.in_path.as_str()
            } else if let Some(first) = o.positional.first() {
                first.as_str()
            } else {
                eprintln!("error: pack requires -i <file_or_dir>\n\n{USAGE}");
                std::process::exit(2);
            };
            if o.out_path.is_empty() {
                eprintln!("error: pack requires -o <out.ikv>\n\n{USAGE}");
                std::process::exit(2);
            }
            let model_path = ensure_model_for_run(&o);
            let eng = Engine::load(&model_path, o.ctx);
            let tk = Tokenizer::load(&eng.g);
            ikv::run_kv_pack(&eng, &tk, in_path, &o.out_path, o.kv_bits);
        }
        "read" => {
            if o.ikv_files.is_empty() {
                eprintln!("error: read requires --ikv <a.ikv,b.ikv,...>\n\n{USAGE}");
                std::process::exit(2);
            }
            if !o.prompt_set {
                eprintln!("error: read requires -p <question> (or -f <file>)\n\n{USAGE}");
                std::process::exit(2);
            }
            let max_new = if o.n_set { o.n } else { 512 };
            let model_path = ensure_model_for_run(&o);
            if o.sparse_read {
                // the pool holds the context; the engine is the scratch space of a mount (one cartridge at a time)
                let sparse_ctx = if o.ctx_set { o.ctx } else { 262144 };
                harness::worker::set_sparse_reserve(sparse_ctx, o.pool_bits);
                let eng = Engine::load(&model_path, harness::worker::resolve_engine_ctx(sparse_ctx, true));
                eng.set_loopcd(o.loopcd.sanitized());
                let tk = Tokenizer::load(&eng.g);
                if let Err(e) = read_sparse::run_kv_read_sparse(&eng, &tk, &o.ikv_files, &o.system, &o.prompt, max_new, sparse_ctx, o.pool_bits, o.top_k) {
                    eprintln!("[ikv-read-sparse] error: {e}");
                    std::process::exit(1);
                }
                return;
            }
            let eng = Engine::load(&model_path, o.ctx);
            eng.set_loopcd(o.loopcd.sanitized());
            let tk = Tokenizer::load(&eng.g);
            ikv::run_kv_read(
                &eng,
                &tk,
                &o.ikv_files,
                &o.system,
                &o.prompt,
                max_new,
                o.seam,
                o.temp,
            );
        }
        "check" => {
            let ctx = if o.ctx_set { o.ctx } else { 8192 };
            let steps = if o.n_set { o.n } else { 32 };
            let model_path = ensure_model_for_run(&o);
            let eng = Engine::load(&model_path, ctx);
            let tk = Tokenizer::load(&eng.g);
            ikv::run_kv_pack_check(&eng, &tk, steps);
        }
        "task-bench" => {
            let ctx = if o.ctx_set { o.ctx } else { 36864 };
            let max_new = if o.n_set { o.n } else { 256 };
            let model_path = ensure_model_for_run(&o);
            let eng = Engine::load(&model_path, ctx);
            let tk = Tokenizer::load(&eng.g);
            let tb_opts = task_bench::TaskBenchOpts {
                max_new,
                top_k_pages: o.top_k,
                effort: o.effort,
                json_out: o.json_out,
                with_kv4: o.with_kv4,
            };
            task_bench::run_task_bench(&eng, &tk, &tb_opts);
        }
        "inspect" => {
            let mut targets = o.positional;
            if !o.in_path.is_empty() {
                targets.insert(0, o.in_path);
            }
            if targets.is_empty() {
                eprintln!("error: inspect requires <file.ikv>\n\n{USAGE}");
                std::process::exit(2);
            }
            let mut failed = false;
            for (idx, p) in targets.iter().enumerate() {
                if idx > 0 {
                    println!();
                }
                if let Err(e) = ikv::inspect_ikv(p) {
                    eprintln!("[ikv] inspect failed: {e}");
                    failed = true;
                }
            }
            if failed {
                std::process::exit(1);
            }
        }
        "tui" | "harness" => {
            apply_fast_defaults(&mut o);
            let model_path = ensure_model_for_run(&o);
            let dspark_path = ensure_dspark_for_run(&o);
            let ctx = if o.ctx_set {
                o.ctx
            } else if o.sparse {
                262144
            } else {
                32768
            };
            let max_new = if o.n_set { o.n } else { 8192 };
            let effort = if o.effort_set { o.effort } else { 0.1 };
            let temp = harness::resolve_tui_temp(o.temp, o.temp_set);
            let workdir = if o.dir != "." {
                o.dir
            } else if let Some(first) = o.positional.first() {
                first.clone()
            } else {
                ".".to_string()
            };
            let h_opts = harness::HarnessOpts {
                workdir,
                shadow_dir: o.shadow_dir,
                model: model_path,
                ctx,
                ctx_set: o.ctx_set,
                max_new,
                kv_bits: o.kv_bits,
                pool_bits: o.pool_bits,
                effort,
                temp,
                top_p: o.top_p,
                strict_edits_only: o.strict_edits_only,
                sandbox: o.sandbox,
                no_tools: o.no_tools,
                no_ikv: o.no_ikv,
                no_slice_ikv: o.no_slice_ikv,
                no_shadow: o.no_shadow,
                plain: o.plain,
                sparse: o.sparse,
                top_k_pages: o.top_k,
                dspark_path,
                spec_k: o.spec_k,
                turbo: o.turbo,
                ws_patch: o.ws_patch,
                n_pass: o.n_pass,
                loopcd: o.loopcd.sanitized(),
                think_compress: o.think_compress,
                think_compress_dir: o.think_compress_dir.clone(),
                think_compress_coda: o.think_compress_coda,
                think_exp_bias: o.think_exp_bias,
                think_exp_bias_path: o.think_exp_bias_path.clone(),
            };
            harness::run_harness(h_opts);
        }
        "serve" | "api" => {
            apply_fast_defaults(&mut o);
            let model_path = ensure_model_for_run(&o);
            let dspark_path = ensure_dspark_for_run(&o);
            let ctx = if o.ctx_set {
                o.ctx
            } else if o.sparse {
                262144
            } else {
                32768
            };
            let effort = if o.effort_set { o.effort } else { 0.1 };
            let workdir = if o.dir != "." {
                o.dir
            } else if let Some(first) = o.positional.first() {
                first.clone()
            } else {
                ".".to_string()
            };
            let s_opts = harness::proxy::ServeOpts {
                workdir,
                shadow_dir: o.shadow_dir,
                host: o.host,
                port: o.port,
                model: model_path,
                ctx,
                ctx_set: o.ctx_set,
                kv_bits: o.kv_bits,
                pool_bits: o.pool_bits,
                effort,
                sparse: o.sparse,
                top_k_pages: o.top_k,
                no_ikv: o.no_ikv,
                no_shadow: o.no_shadow,
                dspark_path,
                spec_k: o.spec_k,
                turbo: o.turbo,
                ws_patch: o.ws_patch,
                n_pass: o.n_pass,
                loopcd: o.loopcd.sanitized(),
                think_compress: o.think_compress,
                think_compress_dir: o.think_compress_dir,
                think_compress_coda: o.think_compress_coda,
                think_exp_bias: o.think_exp_bias,
                think_exp_bias_path: o.think_exp_bias_path,
            };
            harness::proxy::run_serve(s_opts);
        }
        other => {
            eprintln!("error: unknown command '{other}'\n\n{USAGE}");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_vec(args: &[&str]) -> (String, Opts) {
        parse_from(args.iter().map(|s| s.to_string())).expect("parse args")
    }

    #[test]
    fn fast_is_on_by_default_and_negated_by_slow() {
        // Default: --fast is ON -> enables DSpark + ws3p + L17-Coda 5.0
        let (cmd, mut o) = parse_vec(&["serve", "--port", "8080"]);
        assert_eq!(cmd, "serve");
        assert!(o.fast);
        apply_fast_defaults(&mut o);
        assert!(o.dspark_path.is_some());
        assert_eq!(o.turbo, "ws3p");
        assert!((o.think_compress - 5.0).abs() < 1e-6);
        assert!(o.think_compress_coda);

        // --slow negates --fast -> unmodified exact 3-pass lossless baseline
        let (cmd, mut o) = parse_vec(&["tui", "--slow"]);
        assert_eq!(cmd, "tui");
        assert!(!o.fast);
        apply_fast_defaults(&mut o);
        assert!(o.dspark_path.is_none());
        assert!(o.turbo.is_empty());
        assert_eq!(o.think_compress, 0.0);
        assert!(!o.think_compress_coda);

        // --no-fast alias also negates --fast; last flag wins (--slow --fast vs --fast --slow)
        let (_, mut o) = parse_vec(&["api", "--slow", "--fast"]);
        assert!(o.fast);
        apply_fast_defaults(&mut o);
        assert_eq!(o.turbo, "ws3p");

        let (_, mut o) = parse_vec(&["api", "--fast", "--slow"]);
        assert!(!o.fast);
        apply_fast_defaults(&mut o);
        assert!(o.dspark_path.is_none());
        assert_eq!(o.think_compress, 0.0);

        let (_, mut o) = parse_vec(&["serve", "--no-fast"]);
        assert!(!o.fast);
        apply_fast_defaults(&mut o);
        assert!(o.dspark_path.is_none());
    }

    #[test]
    fn fast_respects_explicit_overrides() {
        // Explicit --turbo ws2p overrides ws3p while keeping L17-Coda 5.0
        let (_, mut o) = parse_vec(&["serve", "--turbo", "ws2p"]);
        apply_fast_defaults(&mut o);
        assert_eq!(o.turbo, "ws2p");
        assert!(o.dspark_path.is_some());
        assert!((o.think_compress - 5.0).abs() < 1e-6);
        assert!(o.think_compress_coda);

        // Explicit --think-compress 0 disables thinking compression while keeping ws3p
        let (_, mut o) = parse_vec(&["tui", "--think-compress", "0"]);
        apply_fast_defaults(&mut o);
        assert_eq!(o.turbo, "ws3p");
        assert_eq!(o.think_compress, 0.0);
        assert!(!o.think_compress_coda);

        // Explicit --spec selects lossless DSpark (not ws3p)
        let (_, mut o) = parse_vec(&["serve", "--slow", "--spec"]);
        apply_fast_defaults(&mut o);
        assert!(o.dspark_path.is_some());
        assert!(o.turbo.is_empty());
        assert_eq!(o.think_compress, 0.0);

        // --no-ikv is parsed cleanly for serve
        let (_, o) = parse_vec(&["serve", "--no-ikv", "--port", "9090"]);
        assert!(o.no_ikv);
        assert_eq!(o.port, 9090);
    }
}
