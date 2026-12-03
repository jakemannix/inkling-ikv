mod harness;
mod ikv;
mod pack_list;
mod read_sparse;
mod task_bench;

use inkling::engine::Engine;
use inkling::tokenizer::Tokenizer;

const DEFAULT_MODEL: &str =
    "~/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf";

const USAGE: &str = "inkling-ikv - pre-compiled .ikv KV-cache cartridges & instant multi-file stitching for Inkling 2 Mini

usage:
  inkling-ikv pack-list -i <newline-separated-relative-paths> --dir <workspace> --shadow <cache> [--kv-bits 3|4|16]
  inkling-ikv pack -i <file_or_dir> -o <out.ikv> [--kv-bits 3|4|16] [-m MODEL] [-c CTX]
  inkling-ikv read --ikv <a.ikv,b.ikv,...> -p <question> [--system TEXT] [--seam 0] [-n 512] [--temp 0] [-m MODEL] [-c CTX]
  inkling-ikv read --sparse --ikv <a.ikv,...> -p <question> [-c 262144] [--top-k 0] [--pool-bits 3|4] [-n 512]   (Kv256k-Sparse pool, greedy)
  inkling-ikv inspect <file.ikv> [more.ikv...]
  inkling-ikv check [-n 32] [-m MODEL] [-c 8192]
  inkling-ikv task-bench [-n 256] [--top-k 0] [--effort 0.0] [--json PATH] [--with-kv4] [-m MODEL] [-c 36864]
  inkling-ikv tui [--dir PATH] [--shadow PATH] [--sparse|--dense] [--top-k 0] [--kv-bits 3|4|16] [--pool-bits 3|4] [--effort 0.1] [--temp 1.0] [--notools] [--no-ikv] [--no-slice-ikv] [--sandbox|--no-sandbox] [--strict-edits-only] [--no-shadow] [--plain] [-m MODEL] [-c 262144] [-n 8192]
  inkling-ikv harness [same options as tui]

commands:
  pack        pre-compile a file or directory into a 4 KiB-aligned .ikv KV cartridge
  read        mount & stitch one or more .ikv cartridges and answer a question immediately
  inspect     inspect .ikv header metadata, sections & compression stats (< 1 ms, no model needed)
  check       run GPU roundtrip parity & 3-file multi-cartridge stitching verification
  task-bench  run the 25-task long-context graded benchmark (FP16 Raw vs IKV-K3V2 vs Kv256k-Sparse)
  tui         launch interactive coding-agent TUI harness with live .shadow-ikv/ idle compiler
  harness     alias for `tui`

options:
  -i, --in PATH          input file or directory (pack), or .ikv path (inspect)
  -o, --out PATH         output .ikv cartridge path (pack)
  --dir PATH             workspace root directory for tui/harness (default: .)
  --shadow PATH          shadow .ikv directory for tui/harness (default: <dir>/.shadow-ikv)
  --notools              read-only mode: allow ONLY list_files and read_file (no search/edit/write/delete/shell)
  --no-ikv               disable all .ikv caching, background packing & mounting (raw text prefill only)
  --no-slice-ikv         disable .ikv range-slicing for sed/head/tail/cat & large ranged read_file (keep whole-file .ikv)
  --sandbox              run shell commands in macOS Seatbelt jail (workdir-only, no-net; default ON on macOS)
  --no-sandbox           disable OS sandbox & require interactive approval for shell commands
  --strict-edits-only    prompt for read_file/list_files/search_files & delete_file too (tui/harness)
  --no-shadow            disable idle background .shadow-ikv/ compilation (tui/harness)
  --plain                use line-based non-TUI REPL fallback (tui/harness)
  --kv-bits 3|4|16       on-disk .ikv KV codec: 3 = WHT_K3V2 (default, 6.1x), 4 = WHT_KV4 (3.9x), 16 = exact FP16
  --pool-bits 3|4        in-RAM Kv256k-Sparse pool codec: 4 = WHT_KV4 (default, prevents K3V2 double-quant!), 3 = WHT_K3V2
  --ikv PATH[,PATH...]   comma-separated (or repeatable) .ikv cartridges to mount & stitch (read)
  -p, --prompt TEXT      question / prompt suffix (read)
  -f, --file PATH        read prompt text from a file (read)
  --system TEXT          optional system prompt prefilled before mounted cartridges (read)
  --seam N               boundary tokens recomputed per file seam (default 0)
  -n N                   max new tokens (read: 512; check: 32; task-bench: 256; tui: 8192)
  --temp T               sampling temperature (tui: default 1.0 = Inkling preferred; read: default 0 = greedy)
  --top-p P              nucleus sampling top-p for tui (default 0.95)
  --greedy               same as --temp 0
  --sparse               use Kv256k-Sparse backend (default in tui: 256K ctx, WHT-K3V2 + WHT-2bit-sketch + Tiered-SWA)
  --dense                use legacy Dense FP16 KV backend in tui (32K default ctx)
  --top-k N              Kv256k-Sparse top-K retrieved far pages (task-bench: 0 = auto ~12.5%; tui: 0 = auto [128@64-tok / 64@128-tok])
  --effort F             thinking effort level (task-bench: 0.0; tui/harness: 0.1)
  --json PATH            JSON report path for task-bench (default /tmp/inkling_task_bench_results.json)
  --with-kv4             also evaluate WHT-KV4 .ikv mode in task-bench
  -m, --model PATH       GGUF model file (default: LM Studio's Inkling-2-Mini Q4_K_M)
  -c, --ctx N            context length (default 16384; check: 8192; tui: 262144 sparse / 32768 dense; task-bench: 36864)
  -h, --help             show this help message
  -V, --version          print version";

struct Opts {
    model: String,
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
    strict_edits_only: bool,
    sandbox: bool,
    no_tools: bool,
    no_ikv: bool,
    no_slice_ikv: bool,
    no_shadow: bool,
    plain: bool,
    sparse: bool,
    sparse_read: bool,
    positional: Vec<String>,
}

fn parse() -> (String, Opts) {
    let mut args = std::env::args().skip(1);
    let cmd = args.next().unwrap_or_else(|| "help".into());
    if matches!(cmd.as_str(), "-h" | "--help" | "help") {
        println!("{USAGE}");
        std::process::exit(0);
    }
    if matches!(cmd.as_str(), "-V" | "--version") {
        println!("inkling-ikv {}", env!("CARGO_PKG_VERSION"));
        std::process::exit(0);
    }

    let home = std::env::var("HOME").unwrap_or_default();
    let mut o = Opts {
        model: DEFAULT_MODEL.replace('~', &home),
        ctx: 16384,
        ctx_set: false,
        in_path: String::new(),
        out_path: String::new(),
        kv_bits: 3,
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
        strict_edits_only: false,
        sandbox: harness::sandbox::sandbox_exec_available(),
        no_tools: false,
        no_ikv: false,
        no_slice_ikv: false,
        no_shadow: false,
        plain: false,
        sparse: true,
        sparse_read: false,
        positional: Vec::new(),
    };

    while let Some(a) = args.next() {
        let mut val = |flag: &str| -> String {
            args.next().unwrap_or_else(|| {
                eprintln!("error: missing value for {flag}");
                std::process::exit(2);
            })
        };
        match a.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            "-V" | "--version" => {
                println!("inkling-ikv {}", env!("CARGO_PKG_VERSION"));
                std::process::exit(0);
            }
            "-m" | "--model" => o.model = val(&a),
            "-c" | "--ctx" => {
                let raw: usize = val(&a).parse().unwrap_or_else(|_| {
                    eprintln!("error: invalid integer for {a}");
                    std::process::exit(2);
                });
                o.ctx = raw.max(64).div_ceil(64) * 64;
                o.ctx_set = true;
            }
            "-i" | "--in" => o.in_path = val(&a),
            "-o" | "--out" => o.out_path = val(&a),
            "--kv-bits" => {
                o.kv_bits = val(&a).parse().unwrap_or_else(|_| {
                    eprintln!("error: invalid integer for --kv-bits");
                    std::process::exit(2);
                });
            }
            "--pool-bits" => {
                o.pool_bits = val(&a).parse().unwrap_or_else(|_| {
                    eprintln!("error: invalid integer for --pool-bits");
                    std::process::exit(2);
                });
            }
            "--ikv" => {
                for p in val(&a).split(',') {
                    let s = p.trim();
                    if !s.is_empty() {
                        o.ikv_files.push(s.to_string());
                    }
                }
            }
            "-p" | "--prompt" => {
                o.prompt = val(&a);
                o.prompt_set = true;
            }
            "-f" | "--file" => {
                let p = val(&a);
                o.prompt = std::fs::read_to_string(&p).unwrap_or_else(|e| {
                    eprintln!("error: read prompt file {p}: {e}");
                    std::process::exit(1);
                });
                o.prompt_set = true;
            }
            "--system" => o.system = val(&a),
            "--seam" | "--recompute-seam" => {
                o.seam = val(&a).parse().unwrap_or_else(|_| {
                    eprintln!("error: invalid integer for {a}");
                    std::process::exit(2);
                });
            }
            "-n" => {
                o.n = val(&a).parse().unwrap_or_else(|_| {
                    eprintln!("error: invalid integer for -n");
                    std::process::exit(2);
                });
                o.n_set = true;
            }
            "--temp" => {
                o.temp = val(&a).parse().unwrap_or_else(|_| {
                    eprintln!("error: invalid float for --temp");
                    std::process::exit(2);
                });
                o.temp_set = true;
            }
            "--top-p" => {
                o.top_p = val(&a).parse().unwrap_or_else(|_| {
                    eprintln!("error: invalid float for --top-p");
                    std::process::exit(2);
                });
            }
            "--greedy" => {
                o.temp = 0.0;
                o.temp_set = true;
            }
            "--top-k" => {
                o.top_k = val(&a).parse().unwrap_or_else(|_| {
                    eprintln!("error: invalid integer for --top-k");
                    std::process::exit(2);
                });
            }
            "--effort" => {
                o.effort = val(&a).parse().unwrap_or_else(|_| {
                    eprintln!("error: invalid float for --effort");
                    std::process::exit(2);
                });
                o.effort_set = true;
            }
            "--json" => o.json_out = val(&a),
            "--with-kv4" => o.with_kv4 = true,
            "--dir" => o.dir = val(&a),
            "--shadow" => o.shadow_dir = Some(val(&a)),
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
            s if s.starts_with('-') => {
                eprintln!("error: unknown option {s}\n\n{USAGE}");
                std::process::exit(2);
            }
            pos => o.positional.push(pos.to_string()),
        }
    }

    (cmd, o)
}

fn main() {
    let (cmd, o) = parse();
    match cmd.as_str() {
        "pack-list" => {
            if let Err(e) = pack_list::run(&o) {
                eprintln!("[pack-list] {e}");
                std::process::exit(1);
            }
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
            let eng = Engine::load(&o.model, o.ctx);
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
            if o.sparse_read {
                // the pool holds the context; the engine is the scratch space of a mount (one cartridge at a time)
                let sparse_ctx = if o.ctx_set { o.ctx } else { 262144 };
                harness::worker::set_sparse_reserve(sparse_ctx, o.pool_bits);
                let eng = Engine::load(&o.model, harness::worker::resolve_engine_ctx(sparse_ctx, true));
                let tk = Tokenizer::load(&eng.g);
                if let Err(e) = read_sparse::run_kv_read_sparse(&eng, &tk, &o.ikv_files, &o.system, &o.prompt, max_new, sparse_ctx, o.pool_bits, o.top_k) {
                    eprintln!("[ikv-read-sparse] error: {e}");
                    std::process::exit(1);
                }
                return;
            }
            let eng = Engine::load(&o.model, o.ctx);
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
            let eng = Engine::load(&o.model, ctx);
            let tk = Tokenizer::load(&eng.g);
            ikv::run_kv_pack_check(&eng, &tk, steps);
        }
        "task-bench" => {
            let ctx = if o.ctx_set { o.ctx } else { 36864 };
            let max_new = if o.n_set { o.n } else { 256 };
            let eng = Engine::load(&o.model, ctx);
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
                model: o.model,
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
            };
            harness::run_harness(h_opts);
        }
        other => {
            eprintln!("error: unknown command '{other}'\n\n{USAGE}");
            std::process::exit(2);
        }
    }
}
