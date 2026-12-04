//! Interactive coding-agent TUI harness for `inkling-ikv` (`inkling-ikv tui` / `harness`).
//!
//! Combines:
//! - Strict canonical-path permission policy (`permissions.rs`)
//! - OS-level macOS Seatbelt (`/usr/bin/sandbox-exec`) command sandboxing (`sandbox.rs`)
//! - Live `.shadow-ikv/` manifest & stale-hash tracking (`shadow.rs`)
//! - Real-time Dual Token Telemetry (`telemetry.rs`)
//! - Zero-dependency JSON tool parser & workspace tools (`tools.rs`)
//! - Single-Engine cooperative GPU scheduler with preemptible 256-tok idle background `.ikv`
//!   compilation & live `.ikv` stitch mounting (`worker.rs`)
//! - Split-pane ANSI TUI + `--plain` REPL fallback (`tui.rs`)

pub mod history;
pub mod permissions;
pub mod proxy;
pub mod sandbox;
pub mod shadow;
pub mod slice;
pub mod telemetry;
pub mod tools;
pub mod tui;
pub mod worker;

use crate::harness::permissions::PermissionPolicy;
use crate::harness::shadow::ShadowStore;
use crate::harness::tools::{build_system_prompt, build_system_prompt_read_only};
use crate::harness::tui::{is_interactive_tty, run_plain_loop, run_tui_loop};
use crate::harness::worker::{WorkerConfig, WorkerEvent, WorkerHandle};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

/// Inkling 2 Mini's official preferred sampling defaults (matching `inkling-engine`).
pub const INKLING_DEFAULT_TEMP: f32 = 1.0;
pub const INKLING_DEFAULT_TOP_P: f32 = 0.95;
pub const INKLING_DEFAULT_TOP_K: usize = 64;

/// Resolve sampling temperature for `tui`/`harness`: defaults to Inkling 2 Mini's
/// preferred `1.0` unless explicitly overridden via `--temp` or `--greedy`.
pub fn resolve_tui_temp(temp: f32, temp_set: bool) -> f32 {
    if temp_set {
        temp.max(0.0)
    } else {
        INKLING_DEFAULT_TEMP
    }
}

#[derive(Clone, Debug)]
pub struct HarnessOpts {
    pub workdir: String,
    pub shadow_dir: Option<String>,
    pub model: String,
    pub ctx: usize,
    pub ctx_set: bool,
    pub max_new: usize,
    pub kv_bits: u32,
    pub pool_bits: u32,
    pub effort: f32,
    pub temp: f32,
    pub top_p: f32,
    pub strict_edits_only: bool,
    pub sandbox: bool,
    pub no_tools: bool,
    pub no_ikv: bool,
    pub no_slice_ikv: bool,
    pub no_shadow: bool,
    pub plain: bool,
    pub sparse: bool,
    pub top_k_pages: usize,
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

pub fn run_harness(opts: HarnessOpts) {
    let wd_path = PathBuf::from(&opts.workdir);
    let wd_canon = match std::fs::canonicalize(&wd_path) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("[harness] error: cannot resolve --dir {}: {e}", opts.workdir);
            std::process::exit(1);
        }
    };
    let shadow_path = match &opts.shadow_dir {
        Some(s) if !s.trim().is_empty() => PathBuf::from(s),
        _ => wd_canon.join(".shadow-ikv"),
    };

    let effective_sandbox = !opts.no_tools && opts.sandbox;
    let mut policy = match PermissionPolicy::new_with_sandbox(
        &wd_canon,
        &shadow_path,
        opts.strict_edits_only,
        effective_sandbox,
    ) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("[harness] permission policy error: {e}");
            std::process::exit(1);
        }
    };
    policy.set_read_only_tools(opts.no_tools);

    let mut store = match ShadowStore::open(wd_canon.clone(), policy.shadow_dir().to_path_buf()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[harness] shadow store error: {e}");
            std::process::exit(1);
        }
    };
    let initial_stats = if opts.no_ikv {
        store.stats()
    } else {
        match store.scan_workspace() {
            Ok(st) => st,
            Err(e) => {
                eprintln!("[harness] initial workspace scan warning: {e}");
                store.stats()
            }
        }
    };

    let workdir_name = wd_canon
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("workspace")
        .to_string();
    let model_short = opts
        .model
        .rsplit('/')
        .next()
        .unwrap_or(&opts.model)
        .trim_end_matches(".gguf")
        .to_string();

    let sandbox_desc = if policy.read_only_tools() {
        "NO-TOOLS (read_file & list_files only)"
    } else if policy.sandbox_enabled() {
        "SANDBOX ON (workdir-only, no-net)"
    } else {
        "SANDBOX OFF (shells prompt)"
    };
    if opts.no_ikv {
        eprintln!(
            "[harness] workdir: {} (IKV OFF: raw text prefill only) · {sandbox_desc}",
            wd_canon.display(),
        );
    } else {
        eprintln!(
            "[harness] workdir: {} ({} text files, {} fresh .ikv in {}) · {sandbox_desc}",
            wd_canon.display(),
            initial_stats.total,
            initial_stats.fresh,
            policy.shadow_dir().display()
        );
    }
    let mode_desc = if opts.sparse {
        let sparse_ctx = worker::resolve_sparse_ctx(opts.ctx, opts.ctx_set, true);
        let pt = worker::resolve_sparse_page_toks(sparse_ctx);
        let eff_top_k = worker::resolve_sparse_top_k(opts.top_k_pages, pt);
        let pbits = if opts.pool_bits == 3 { "K3V2" } else { "KV4" };
        format!("Kv256k-Sparse (ctx={sparse_ctx}, {pbits}, page={pt}, top-k={eff_top_k})")
    } else {
        format!("Dense FP16 (ctx={})", opts.ctx)
    };
    let temp_desc = if opts.temp <= 0.0 {
        "greedy (temp=0)".to_string()
    } else {
        format!(
            "temp={}, top_p={}, top_k={}",
            opts.temp, opts.top_p, INKLING_DEFAULT_TOP_K
        )
    };
    let spec_desc = if opts.dspark_path.is_some() {
        if !opts.turbo.is_empty() {
            format!(", spec=Turbo({})", opts.turbo)
        } else if opts.spec_k == 0 {
            ", spec=DSpark+SAM(auto)".to_string()
        } else {
            ", spec=DSpark+SAM".to_string()
        }
    } else {
        String::new()
    };
    let lcd_tag = opts.loopcd.tag();
    let lcd_desc = if lcd_tag.is_empty() {
        String::new()
    } else {
        format!(", {lcd_tag}")
    };
    eprintln!(
        "[harness] loading single-engine Inkling 2 Mini [{mode_desc}, kv-bits={}, effort={}, {temp_desc}{spec_desc}{lcd_desc}]...",
        opts.kv_bits, opts.effort
    );

    let shadow_arc = Arc::new(Mutex::new(store));
    let worker_cfg = WorkerConfig {
        model: opts.model.clone(),
        ctx: opts.ctx,
        ctx_set: opts.ctx_set,
        kv_bits: opts.kv_bits,
        pool_bits: opts.pool_bits,
        effort: opts.effort,
        max_new: opts.max_new,
        temp: opts.temp,
        top_p: opts.top_p,
        no_shadow: opts.no_shadow || opts.no_ikv,
        no_ikv: opts.no_ikv,
        sparse: opts.sparse,
        top_k_pages: opts.top_k_pages,
        no_tools: opts.no_tools,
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
        system_prompt: if opts.no_tools {
            build_system_prompt_read_only(&workdir_name)
        } else {
            build_system_prompt(&workdir_name)
        },
    };
    let worker = WorkerHandle::spawn(worker_cfg, Arc::clone(&shadow_arc));

    // Wait for Engine::load on Thread 2 BEFORE entering alternate screen so load diagnostics
    // print cleanly and startup errors exit without terminal flicker.
    let (max_ctx, kv_mode_label) = loop {
        match worker.evt_rx.recv() {
            Ok(WorkerEvent::Ready {
                vocab,
                max_ctx,
                kv_mode_label,
            }) => {
                eprintln!(
                    "[harness] engine ready (vocab={vocab}, max_ctx={max_ctx}, backend={kv_mode_label})"
                );
                break (max_ctx, kv_mode_label);
            }
            Ok(WorkerEvent::InitError(e)) => {
                eprintln!("[harness] startup error: {e}");
                worker.shutdown();
                std::process::exit(1);
            }
            Ok(_) => {}
            Err(_) => {
                eprintln!("[harness] GPU worker exited unexpectedly during load");
                std::process::exit(1);
            }
        }
    };

    let use_plain = opts.plain || !is_interactive_tty();
    let res = if use_plain {
        run_plain_loop(
            workdir_name,
            model_short,
            kv_mode_label,
            opts.effort,
            opts.temp,
            opts.top_p,
            max_ctx,
            opts.no_ikv,
            opts.no_slice_ikv,
            policy,
            shadow_arc,
            worker,
        )
    } else {
        run_tui_loop(
            workdir_name,
            model_short,
            kv_mode_label,
            opts.effort,
            opts.temp,
            opts.top_p,
            max_ctx,
            opts.no_ikv,
            opts.no_slice_ikv,
            policy,
            shadow_arc,
            worker,
        )
    };

    if let Err(e) = res {
        eprintln!("[harness] error: {e}");
        std::process::exit(1);
    }
}

// =============================================================================
// CPU-Only Unit Tests (ZERO GGUF Load, ZERO GPU Allocations)
// =============================================================================

#[cfg(test)]
mod tests {
    use super::permissions::{PermissionDecision, PermissionPolicy, ToolAction};
    use super::shadow::{ShadowState, ShadowStore, MAX_SHADOW_FILE_BYTES};
    use super::telemetry::TokenTelemetry;
    use super::tools::{
        build_tool_declare_json, exec_edit_file, extract_tool_calls, parse_json,
        parse_native_tool_call, strip_tool_call_blocks, ParsedToolCall,
    };
    use std::os::unix::fs::symlink;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TestDir {
        path: PathBuf,
    }

    impl TestDir {
        fn new(label: &str) -> Self {
            let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let p = std::env::temp_dir().join(format!(
                "inkling_harness_test_{}_{}_{seq}",
                label,
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).expect("create test temp dir");
            Self { path: p }
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn test_permission_policy_in_workdir_traversal_symlinks_protected_and_strict() {
        let root = TestDir::new("perm");
        let workdir = root.path().join("ws");
        let outside = root.path().join("outside");
        std::fs::create_dir_all(workdir.join("src")).unwrap();
        std::fs::create_dir_all(workdir.join(".git/hooks")).unwrap();
        std::fs::create_dir_all(workdir.join(".shadow-ikv")).unwrap();
        std::fs::create_dir_all(&outside).unwrap();

        std::fs::write(workdir.join("src/lib.rs"), "pub fn ok() {}\n").unwrap();
        std::fs::write(outside.join("secret.txt"), "top secret\n").unwrap();
        std::fs::write(workdir.join(".git/config"), "[core]\n").unwrap();

        // Live symlink escaping workdir & broken symlink pointing outside workdir
        symlink(&outside, workdir.join("escape_dir")).unwrap();
        symlink(outside.join("future_file.txt"), workdir.join("broken_escape")).unwrap();

        let shadow_dir = workdir.join(".shadow-ikv");
        let mut policy = PermissionPolicy::new(&workdir, &shadow_dir, false).unwrap();

        // 1. In-workdir edit & new nested write -> AutoAllow
        let d_edit = policy
            .evaluate(&ToolAction::EditFile {
                path: "src/lib.rs".into(),
                old_len: 4,
                new_len: 5,
            })
            .unwrap();
        assert!(matches!(d_edit, PermissionDecision::AutoAllow { .. }));

        let d_new = policy
            .evaluate(&ToolAction::WriteFile {
                path: "src/brand_new_dir/mod.rs".into(),
                bytes: 20,
            })
            .unwrap();
        assert!(matches!(d_new, PermissionDecision::AutoAllow { .. }));

        // 2. `../` traversal (both existing and via non-existent prefix) -> RequirePrompt!
        for bad_path in [
            "../outside/secret.txt",
            "src/../../outside/secret.txt",
            "does_not_exist/../../outside/new.txt",
        ] {
            let d_w = policy
                .evaluate(&ToolAction::WriteFile {
                    path: bad_path.into(),
                    bytes: 10,
                })
                .unwrap();
            assert!(
                matches!(d_w, PermissionDecision::RequirePrompt { .. }),
                "traversal write must prompt: {bad_path}"
            );

            let d_r = policy
                .evaluate(&ToolAction::ReadFile {
                    path: bad_path.into(),
                })
                .unwrap();
            assert!(
                matches!(d_r, PermissionDecision::RequirePrompt { .. }),
                "traversal read must prompt: {bad_path}"
            );
        }

        // 3. Symlink escape (both live symlink dir and broken symlink target) -> RequirePrompt!
        let d_sym_r = policy
            .evaluate(&ToolAction::ReadFile {
                path: "escape_dir/secret.txt".into(),
            })
            .unwrap();
        assert!(matches!(d_sym_r, PermissionDecision::RequirePrompt { .. }));

        let d_sym_w = policy
            .evaluate(&ToolAction::WriteFile {
                path: "escape_dir/pwn.txt".into(),
                bytes: 3,
            })
            .unwrap();
        assert!(matches!(d_sym_w, PermissionDecision::RequirePrompt { .. }));

        let d_broken_w = policy
            .evaluate(&ToolAction::WriteFile {
                path: "broken_escape".into(),
                bytes: 3,
            })
            .unwrap();
        assert!(
            matches!(d_broken_w, PermissionDecision::RequirePrompt { .. }),
            "broken symlink pointing outside workdir must NEVER auto-allow"
        );

        // 4. `.git/` and `.shadow-ikv/` edit/write protection -> RequirePrompt!
        for prot in [
            ".git/config",
            ".git/hooks/pre-commit",
            ".shadow-ikv/manifest.tsv",
            ".shadow-ikv/deadbeef.ikv",
        ] {
            let d = policy
                .evaluate(&ToolAction::WriteFile {
                    path: prot.into(),
                    bytes: 8,
                })
                .unwrap();
            assert!(
                matches!(d, PermissionDecision::RequirePrompt { .. }),
                "protected path must prompt: {prot}"
            );
        }

        // 5. `delete_file` even inside workdir -> ALWAYS RequirePrompt!
        let d_del = policy
            .evaluate(&ToolAction::DeleteFile {
                path: "src/lib.rs".into(),
            })
            .unwrap();
        assert!(matches!(d_del, PermissionDecision::RequirePrompt { .. }));

        // 6. `run_command` -> ALWAYS RequirePrompt, session grant applies ONLY to exact cmd!
        let d_cmd = policy
            .evaluate(&ToolAction::RunCommand {
                command: "cargo test --offline".into(),
            })
            .unwrap();
        let key = match d_cmd {
            PermissionDecision::RequirePrompt { session_key, .. } => session_key,
            other => panic!("expected RequirePrompt for run_command, got {other:?}"),
        };
        policy.grant_session(key);

        let d_cmd_same = policy
            .evaluate(&ToolAction::RunCommand {
                command: "cargo test --offline".into(),
            })
            .unwrap();
        assert!(matches!(d_cmd_same, PermissionDecision::SessionAllow { .. }));

        let d_cmd_other = policy
            .evaluate(&ToolAction::RunCommand {
                command: "rm -rf /tmp/foo".into(),
            })
            .unwrap();
        assert!(matches!(d_cmd_other, PermissionDecision::RequirePrompt { .. }));

        // 7. Default read auto-allow vs `--strict-edits-only` prompting reads while keeping edits auto!
        let d_read_default = policy
            .evaluate(&ToolAction::ReadFile {
                path: "src/lib.rs".into(),
            })
            .unwrap();
        assert!(matches!(d_read_default, PermissionDecision::AutoAllow { .. }));

        assert!(policy.toggle_strict());
        let d_read_strict = policy
            .evaluate(&ToolAction::ReadFile {
                path: "src/lib.rs".into(),
            })
            .unwrap();
        assert!(matches!(d_read_strict, PermissionDecision::RequirePrompt { .. }));

        let d_list_strict = policy
            .evaluate(&ToolAction::ListFiles { path: ".".into() })
            .unwrap();
        assert!(matches!(d_list_strict, PermissionDecision::RequirePrompt { .. }));

        let d_edit_strict = policy
            .evaluate(&ToolAction::EditFile {
                path: "src/lib.rs".into(),
                old_len: 2,
                new_len: 2,
            })
            .unwrap();
        assert!(
            matches!(d_edit_strict, PermissionDecision::AutoAllow { .. }),
            "in-workdir edits stay auto-allowed in strict-edits-only mode"
        );
    }

    #[test]
    fn test_shadow_store_scan_manifest_staleness_and_priority_requeue() {
        let root = TestDir::new("shadow");
        let workdir = root.path().join("repo");
        let shadow_dir = workdir.join(".shadow-ikv");
        std::fs::create_dir_all(workdir.join("src")).unwrap();
        std::fs::create_dir_all(workdir.join("target/debug")).unwrap();
        std::fs::create_dir_all(workdir.join("node_modules/pkg")).unwrap();
        std::fs::create_dir_all(workdir.join(".git/objects")).unwrap();

        std::fs::write(workdir.join("src/a.rs"), "pub const A: u32 = 1;\n").unwrap();
        std::fs::write(workdir.join("src/b.rs"), "pub const B: u32 = 2;\n").unwrap();
        // Skipped files: binary NUL byte, > 512 KiB, skipped dirs
        std::fs::write(workdir.join("src/blob.dat"), b"abc\0def").unwrap();
        std::fs::write(
            workdir.join("src/huge.txt"),
            vec![b'x'; (MAX_SHADOW_FILE_BYTES + 128) as usize],
        )
        .unwrap();
        std::fs::write(workdir.join("target/debug/out.rs"), "ignored").unwrap();
        std::fs::write(workdir.join("node_modules/pkg/index.js"), "ignored").unwrap();
        std::fs::write(workdir.join(".git/objects/x"), "ignored").unwrap();

        let wd_canon = std::fs::canonicalize(&workdir).unwrap();
        let mut store = ShadowStore::open(wd_canon.clone(), shadow_dir.clone()).unwrap();
        let st = store.scan_workspace().unwrap();
        assert_eq!(st.total, 2, "only src/a.rs and src/b.rs should be indexed");
        assert_eq!(st.queued, 2);
        assert!(store.manifest_path().is_file());

        // Mark src/a.rs as Fresh with a placeholder `.ikv` on disk & persist manifest
        let entry_a = store.entry("src/a.rs").unwrap().clone();
        let ikv_name = format!("{:016x}.ikv", entry_a.fnv1a_hash);
        std::fs::write(shadow_dir.join(&ikv_name), b"IKV1_PLACEHOLDER").unwrap();
        store
            .mark_fresh(
                "src/a.rs",
                entry_a.fnv1a_hash,
                entry_a.size,
                entry_a.mtime_secs,
                ikv_name.clone(),
                128,
                16,
            )
            .unwrap();

        // Reload ShadowStore fresh from manifest.tsv and verify Fresh state survives + hits!
        let mut reloaded = ShadowStore::open(wd_canon.clone(), shadow_dir.clone()).unwrap();
        let st2 = reloaded.scan_workspace().unwrap();
        assert_eq!(st2.fresh, 1);
        assert_eq!(st2.queued, 1);
        assert!(reloaded.fresh_ikv_for("src/a.rs").is_some());

        // Edit src/a.rs with the EXACT SAME byte length (same-second mtime & same size!)
        let summary = exec_edit_file(
            &wd_canon.join("src/a.rs"),
            "pub const A: u32 = 1;",
            "pub const A: u32 = 9;",
            false,
        )
        .unwrap();
        assert_eq!(summary.replacements, 1);

        // Live hash check in `fresh_ikv_for` MUST immediately detect staleness & bump to front!
        assert!(reloaded.fresh_ikv_for("src/a.rs").is_none());
        assert_eq!(
            reloaded.entry("src/a.rs").unwrap().status,
            ShadowState::Stale
        );
        let q = reloaded.queue_snapshot();
        assert_eq!(q.first().map(|s| s.as_str()), Some("src/a.rs"));

        // Re-scan after edit also keeps src/a.rs Stale and prioritized ahead of src/b.rs
        let mut reloaded2 = ShadowStore::open(wd_canon, shadow_dir).unwrap();
        let st3 = reloaded2.scan_workspace().unwrap();
        assert_eq!(st3.stale, 1);
        assert_eq!(st3.fresh, 0);
        assert_eq!(
            reloaded2.pop_next_compile().unwrap().rel_path,
            "src/a.rs"
        );
    }

    #[test]
    fn test_tool_call_json_extraction_and_edit_file_exact_replacement() {
        let model_out = r#"I will inspect the file and apply the fix.
<tool_call>{"tool":"read_file","path":"src/main.rs","start_line":1,"end_line":40}</tool_call>
<tool_call>
```json
{
  "tool": "edit_file",
  "path": "src/demo.rs",
  "old_str": "let x = \"old\nval\\t\u0041\";",
  "new_str": "let x = \"new\nval\\tB\";"
}
```
</tool_call>
<tool_call>{"tool":"run_command","command":"cargo test --offline"}"#;

        let calls = extract_tool_calls(model_out);
        assert_eq!(calls.len(), 3);
        assert_eq!(
            calls[0].as_ref().unwrap(),
            &ParsedToolCall::ReadFile {
                path: "src/main.rs".into(),
                start_line: Some(1),
                end_line: Some(40),
            }
        );
        assert_eq!(
            calls[1].as_ref().unwrap(),
            &ParsedToolCall::EditFile {
                path: "src/demo.rs".into(),
                old_str: "let x = \"old\nval\\tA\";".into(),
                new_str: "let x = \"new\nval\\tB\";".into(),
                replace_all: false,
            }
        );
        assert_eq!(
            calls[2].as_ref().unwrap(),
            &ParsedToolCall::RunCommand {
                command: "cargo test --offline".into(),
            }
        );

        let prose = strip_tool_call_blocks(model_out);
        assert_eq!(prose, "I will inspect the file and apply the fix.");

        // Test `exec_edit_file` exact replacement semantics
        let root = TestDir::new("edit");
        let f = root.path().join("sample.rs");
        std::fs::write(&f, "fn foo() { let a = 1; }\nfn bar() { let a = 1; }\n").unwrap();

        // Ambiguous match fails when replace_all == false
        assert!(exec_edit_file(&f, "let a = 1;", "let a = 2;", false).is_err());
        // Missing text fails
        assert!(exec_edit_file(&f, "nonexistent", "x", false).is_err());
        // Empty old_str fails
        assert!(exec_edit_file(&f, "", "x", false).is_err());

        // Unique match succeeds
        let s1 = exec_edit_file(&f, "fn foo() { let a = 1; }", "fn foo() { let a = 42; }", false)
            .unwrap();
        assert_eq!(s1.replacements, 1);
        let after1 = std::fs::read_to_string(&f).unwrap();
        assert!(after1.contains("let a = 42;"));
        assert!(after1.contains("fn bar() { let a = 1; }"));

        // replace_all == true replaces every match
        let s2 = exec_edit_file(&f, "let a", "let b", true).unwrap();
        assert_eq!(s2.replacements, 2);
        let after2 = std::fs::read_to_string(&f).unwrap();
        assert_eq!(after2, "fn foo() { let b = 42; }\nfn bar() { let b = 1; }\n");
    }

    #[test]
    fn test_dual_token_telemetry_accounting_math() {
        let mut t = TokenTelemetry::new(32768);
        assert_eq!(t.naive_tok(), 0);
        assert_eq!(t.prefilled_tok(), 0);
        assert_eq!(t.skipped_pct(), 0.0);
        assert_eq!(t.attn_swa_tok(), 0);
        assert_eq!(t.attn_global_tok(), 0);
        assert_eq!(t.sparse_equiv_tok(), 0);

        // Short context (T = 512 <= 1024): SWA == Global == Sparse == 512
        t.sys_tok = 200;
        t.raw_text_tok = 212;
        t.generated_tok = 100;
        assert_eq!(t.naive_tok(), 512);
        assert_eq!(t.prefilled_tok(), 512);
        assert_eq!(t.attn_swa_tok(), 512);
        assert_eq!(t.attn_global_tok(), 512);
        assert!((t.attn_48l_avg() - 512.0).abs() < 1e-6);
        assert_eq!(t.sparse_equiv_tok(), 512);

        // Long context with massive `.ikv` hits:
        // sys 200 + raw 400 + gen 200 = 800 computed, mounted_ikv = 34,400 -> naive = 35,200!
        t.raw_text_tok = 400;
        t.generated_tok = 200;
        t.mounted_ikv_tok = 34_400;
        assert_eq!(t.naive_tok(), 35_200);
        assert_eq!(t.prefilled_tok(), 800);
        assert_eq!(t.skipped_tok(), 34_400);
        assert!((t.skipped_pct() - (34_400.0 / 35_200.0) * 100.0).abs() < 1e-6);
        assert_eq!(t.attn_swa_tok(), 1024);
        assert_eq!(t.attn_global_tok(), 35_200);
        let expected_48l = (40.0 * 1024.0 + 8.0 * 35_200.0) / 48.0;
        assert!((t.attn_48l_avg() - expected_48l).abs() < 1e-6);
        // Kv256k-Sparse: min(35200,1024) + min(34176, 64*128) + ceil(34176/128)
        //              = 1024 + 8192 + 267 = 9483
        assert_eq!(t.sparse_equiv_tok(), 1024 + 8192 + 267);
        assert!((t.fp16_full_kv_kib() - 35_200.0 * 32.0).abs() < 1e-6);
        assert!((t.ikv_equiv_kib() - 35_200.0 * 5.5).abs() < 1e-6);

        let bar = t.format_status_bar();
        assert!(bar.contains("35.2K naive"));
        assert!(bar.contains("800 computed"));
        assert!(bar.contains("97.7% skipped"));
        assert!(bar.contains("SWA 1.0K / Glob 35.2K"));
    }

    #[test]
    fn test_native_inkling_tool_declare_and_parsing() {
        // 1. tool_declare schema must be valid JSON containing all 7 tools
        let schema = parse_json(build_tool_declare_json()).expect("valid tool_declare JSON");
        match schema {
            super::tools::JsonValue::Array(items) => assert_eq!(items.len(), 7),
            other => panic!("expected array of 7 tool specs, got {other:?}"),
        }

        // 2. Native Inkling `{"name":"...","args":{...}}` format
        let c1 = parse_native_tool_call(
            "list_files",
            r#"{"name":"list_files","args":{"path":"."}}"#,
        )
        .unwrap();
        assert_eq!(
            c1,
            ParsedToolCall::ListFiles {
                path: ".".into(),
                max_depth: 6,
            }
        );

        // 3. Flat format `{"name":"list_files","path":"."}` (seen in live Inkling output)
        let c2 = parse_native_tool_call("list_files", r#"{"name":"list_files","path":"."}"#)
            .unwrap();
        assert_eq!(c2, c1);

        // 4. Header-hint-only args `{"path":"a.js","content":"hi"}` + trailing comma tolerance
        let c3 = parse_native_tool_call(
            "write_file",
            r#"{"path":"a.js","content":"hi",}"#,
        )
        .unwrap();
        assert_eq!(
            c3,
            ParsedToolCall::WriteFile {
                path: "a.js".into(),
                content: "hi".into(),
            }
        );
    }

    #[test]
    fn test_search_files_alternation_and_ctx_limits() {
        let root = TestDir::new("search_alt");
        let workdir = root.path();
        std::fs::create_dir_all(workdir.join("src")).unwrap();
        std::fs::write(
            workdir.join("src/sample.rs"),
            "struct AgentApp {}\nfn handle_slash() {}\n// /help and /clear\n",
        )
        .unwrap();

        let out = super::tools::exec_search_files(
            &workdir.join("src/sample.rs"),
            workdir,
            "/help|/clear|handle_slash|AgentApp",
        )
        .unwrap();
        assert!(out.contains("src/sample.rs:1: struct AgentApp {}"));
        assert!(out.contains("src/sample.rs:2: fn handle_slash() {}"));
        assert!(out.contains("src/sample.rs:3: // /help and /clear"));

        let out_esc = super::tools::exec_search_files(
            &workdir.join("src/sample.rs"),
            workdir,
            r"AgentApp\|handle_slash",
        )
        .unwrap();
        assert!(out_esc.contains("AgentApp"));
        assert!(out_esc.contains("handle_slash"));

        let none = super::tools::exec_search_files(
            &workdir.join("src/sample.rs"),
            workdir,
            "definitely_missing_xyz",
        )
        .unwrap();
        assert!(none.starts_with("(no matches"));

        // Verify Dense & Sparse ctx sizing honors `-c 128000` (not clamped to 65536!)
        assert_eq!(super::worker::resolve_engine_ctx(128000, false), 128000);
        assert_eq!(super::worker::resolve_engine_ctx(32768, false), 32768);
        assert_eq!(super::worker::resolve_engine_ctx(300000, false), 262016);
        assert_eq!(super::worker::resolve_sparse_ctx(128000, true, true), 128000);
        assert_eq!(super::worker::resolve_sparse_ctx(32768, false, false), 262144);
    }

    #[test]
    fn test_tui_sampling_defaults_and_temp_override() {
        // Default tui/harness sampling uses Inkling 2 Mini's preferred temp=1.0, top_p=0.95, top_k=64.
        assert_eq!(super::resolve_tui_temp(0.0, false), 1.0);
        assert_eq!(super::INKLING_DEFAULT_TEMP, 1.0);
        assert!((super::INKLING_DEFAULT_TOP_P - 0.95).abs() < 1e-6);
        assert_eq!(super::INKLING_DEFAULT_TOP_K, 64);
        // Explicit --greedy / --temp 0 / custom --temp overrides cleanly.
        assert_eq!(super::resolve_tui_temp(0.0, true), 0.0);
        assert_eq!(super::resolve_tui_temp(-0.5, true), 0.0);
        assert!((super::resolve_tui_temp(0.7, true) - 0.7).abs() < 1e-6);
    }

    #[test]
    fn test_sparse_page_toks_and_top_k_resolution() {
        // Keep finer 64-token pages up through 256K (262_144); step to 128-token pages above 256K.
        assert_eq!(super::worker::resolve_sparse_page_toks(65_536), 64);
        assert_eq!(super::worker::resolve_sparse_page_toks(128_000), 64);
        assert_eq!(super::worker::resolve_sparse_page_toks(131_072), 64);
        assert_eq!(super::worker::resolve_sparse_page_toks(262_144), 64);
        assert_eq!(super::worker::resolve_sparse_page_toks(262_145), 128);
        assert_eq!(super::worker::resolve_sparse_page_toks(524_288), 128);

        // Auto top_k (0) maintains identical 8,192-token sharp far-attention budget.
        assert_eq!(super::worker::resolve_sparse_top_k(0, 64), 128);
        assert_eq!(super::worker::resolve_sparse_top_k(0, 128), 64);

        // Explicit --top-k overrides are clamped to 1..=128.
        assert_eq!(super::worker::resolve_sparse_top_k(1, 64), 1);
        assert_eq!(super::worker::resolve_sparse_top_k(32, 64), 32);
        assert_eq!(super::worker::resolve_sparse_top_k(96, 128), 96);
        assert_eq!(super::worker::resolve_sparse_top_k(256, 64), 128);

        // Enriched shell PATH exposes installed toolchain dirs without filesystem search
        let enriched = super::tools::build_enriched_shell_path();
        assert!(!enriched.is_empty());
    }

    #[test]
    fn test_permission_policy_sandbox_mode() {
        let root = TestDir::new("perm_sbx");
        let workdir = root.path().join("ws");
        let outside = root.path().join("outside");
        std::fs::create_dir_all(workdir.join("src")).unwrap();
        std::fs::create_dir_all(workdir.join(".git/hooks")).unwrap();
        std::fs::create_dir_all(workdir.join(".shadow-ikv")).unwrap();
        std::fs::create_dir_all(&outside).unwrap();

        std::fs::write(workdir.join("src/lib.rs"), "pub fn ok() {}\n").unwrap();
        std::fs::write(outside.join("secret.txt"), "top secret\n").unwrap();
        std::fs::write(workdir.join(".git/config"), "[core]\n").unwrap();
        std::fs::write(workdir.join(".shadow-ikv/manifest.tsv"), "# m\n").unwrap();
        symlink(&outside, workdir.join("escape_dir")).unwrap();

        let shadow_dir = workdir.join(".shadow-ikv");

        // With sandbox = false: run_command & delete_file ALWAYS prompt.
        let p_off = PermissionPolicy::new_with_sandbox(&workdir, &shadow_dir, false, false).unwrap();
        assert!(!p_off.sandbox_enabled());
        assert!(p_off.sandbox_config().is_none());
        assert!(matches!(
            p_off
                .evaluate(&ToolAction::RunCommand {
                    command: "cargo test --offline".into(),
                })
                .unwrap(),
            PermissionDecision::RequirePrompt { .. }
        ));
        assert!(matches!(
            p_off
                .evaluate(&ToolAction::DeleteFile {
                    path: "src/lib.rs".into(),
                })
                .unwrap(),
            PermissionDecision::RequirePrompt { .. }
        ));

        if !super::sandbox::sandbox_exec_available() {
            // Non-macOS host: requesting sandbox fails closed.
            assert!(
                PermissionPolicy::new_with_sandbox(&workdir, &shadow_dir, false, true).is_err()
            );
            return;
        }

        // With sandbox = true (macOS): run_command & in-workdir delete_file auto-allow!
        let mut p_on =
            PermissionPolicy::new_with_sandbox(&workdir, &shadow_dir, false, true).unwrap();
        assert!(p_on.sandbox_enabled());
        let sbx_cfg = p_on.sandbox_config().expect("sandbox config present");
        assert!(!sbx_cfg.allow_network);

        let d_cmd = p_on
            .evaluate(&ToolAction::RunCommand {
                command: "cargo test --offline".into(),
            })
            .unwrap();
        assert!(
            matches!(
                d_cmd,
                PermissionDecision::AutoAllow { ref reason, resolved_path: None }
                    if reason.contains("sandboxed shell")
            ),
            "expected sandboxed AutoAllow for run_command, got {d_cmd:?}"
        );

        let d_del_in = p_on
            .evaluate(&ToolAction::DeleteFile {
                path: "src/lib.rs".into(),
            })
            .unwrap();
        assert!(
            matches!(
                d_del_in,
                PermissionDecision::AutoAllow { ref reason, resolved_path: Some(_) }
                    if reason.contains("sandboxed in-workdir delete")
            ),
            "expected sandboxed AutoAllow for in-workdir delete, got {d_del_in:?}"
        );

        // Protected dirs (.git, .shadow-ikv), workdir root, and external paths MUST STILL prompt!
        for bad_del in [
            ".git/config",
            ".shadow-ikv/manifest.tsv",
            "../outside/secret.txt",
            "escape_dir/secret.txt",
            ".",
        ] {
            let d = p_on
                .evaluate(&ToolAction::DeleteFile {
                    path: bad_del.into(),
                })
                .unwrap();
            assert!(
                matches!(d, PermissionDecision::RequirePrompt { .. }),
                "delete_file must still prompt for {bad_del}, got {d:?}"
            );
        }
        for bad_write in [
            ".git/hooks/pre-commit",
            ".shadow-ikv/manifest.tsv",
            "../outside/pwn.txt",
            "escape_dir/pwn.txt",
        ] {
            let d = p_on
                .evaluate(&ToolAction::WriteFile {
                    path: bad_write.into(),
                    bytes: 4,
                })
                .unwrap();
            assert!(
                matches!(d, PermissionDecision::RequirePrompt { .. }),
                "write_file must still prompt for {bad_write}, got {d:?}"
            );
        }

        // --strict-edits-only keeps reads AND deletes prompting (while sandboxed shell still runs jailed)
        assert!(p_on.toggle_strict());
        assert!(matches!(
            p_on.evaluate(&ToolAction::ReadFile {
                path: "src/lib.rs".into(),
            })
            .unwrap(),
            PermissionDecision::RequirePrompt { .. }
        ));
        assert!(matches!(
            p_on.evaluate(&ToolAction::DeleteFile {
                path: "src/lib.rs".into(),
            })
            .unwrap(),
            PermissionDecision::RequirePrompt { .. }
        ));
        assert!(matches!(
            p_on.evaluate(&ToolAction::EditFile {
                path: "src/lib.rs".into(),
                old_len: 1,
                new_len: 1,
            })
            .unwrap(),
            PermissionDecision::AutoAllow { .. }
        ));
        assert!(matches!(
            p_on.evaluate(&ToolAction::RunCommand {
                command: "echo hi".into(),
            })
            .unwrap(),
            PermissionDecision::AutoAllow { .. }
        ));

        // Toggling sandbox OFF via set_sandbox(false) restores prompts for shells & deletes
        assert!(!p_on.toggle_strict());
        assert!(!p_on.set_sandbox(false).unwrap());
        assert!(p_on.sandbox_config().is_none());
        assert!(matches!(
            p_on.evaluate(&ToolAction::RunCommand {
                command: "echo hi".into(),
            })
            .unwrap(),
            PermissionDecision::RequirePrompt { .. }
        ));
        assert!(matches!(
            p_on.evaluate(&ToolAction::DeleteFile {
                path: "src/lib.rs".into(),
            })
            .unwrap(),
            PermissionDecision::RequirePrompt { .. }
        ));

        // Re-enabling sandbox via set_sandbox(true)
        assert!(p_on.set_sandbox(true).unwrap());
        assert!(matches!(
            p_on.evaluate(&ToolAction::RunCommand {
                command: "echo hi".into(),
            })
            .unwrap(),
            PermissionDecision::AutoAllow { .. }
        ));
    }

    #[test]
    fn test_notools_read_only_mode() {
        // 1. Read-only tool declaration exposes ONLY list_files and read_file
        let ro_schema = parse_json(super::tools::build_tool_declare_json_read_only())
            .expect("valid read-only tool_declare JSON");
        match ro_schema {
            super::tools::JsonValue::Array(items) => {
                assert_eq!(items.len(), 2);
                let names: Vec<String> = items
                    .iter()
                    .filter_map(|v| v.get("name").and_then(|n| n.as_str()).map(|s| s.to_string()))
                    .collect();
                assert_eq!(names, vec!["list_files", "read_file"]);
            }
            other => panic!("expected array of 2 read-only tool specs, got {other:?}"),
        }

        // Full tool declaration still has all 7 tools untouched
        let full_schema = parse_json(build_tool_declare_json()).expect("valid full schema");
        match full_schema {
            super::tools::JsonValue::Array(items) => assert_eq!(items.len(), 7),
            other => panic!("expected 7 full tool specs, got {other:?}"),
        }

        // 2. PermissionPolicy with read_only_tools = true allows ONLY in-workdir read/list
        let root = TestDir::new("notools");
        let workdir = root.path().join("ws");
        let outside = root.path().join("outside");
        std::fs::create_dir_all(workdir.join("docs")).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(workdir.join("docs/a.md"), "# hello\n").unwrap();
        std::fs::write(outside.join("secret.txt"), "nope\n").unwrap();
        symlink(&outside, workdir.join("escape_dir")).unwrap();

        let shadow_dir = workdir.join(".shadow-ikv");
        let mut policy = PermissionPolicy::new_with_sandbox(&workdir, &shadow_dir, false, false)
            .unwrap();
        policy.set_read_only_tools(true);
        assert!(policy.read_only_tools());

        // Allowed: in-workdir read_file and list_files
        assert!(matches!(
            policy
                .evaluate(&ToolAction::ReadFile {
                    path: "docs/a.md".into(),
                })
                .unwrap(),
            PermissionDecision::AutoAllow { .. }
        ));
        assert!(matches!(
            policy
                .evaluate(&ToolAction::ListFiles {
                    path: ".".into(),
                })
                .unwrap(),
            PermissionDecision::AutoAllow { .. }
        ));

        // External read/list still require prompt (containment preserved)
        assert!(matches!(
            policy
                .evaluate(&ToolAction::ReadFile {
                    path: "../outside/secret.txt".into(),
                })
                .unwrap(),
            PermissionDecision::RequirePrompt { .. }
        ));
        assert!(matches!(
            policy
                .evaluate(&ToolAction::ListFiles {
                    path: "escape_dir".into(),
                })
                .unwrap(),
            PermissionDecision::RequirePrompt { .. }
        ));

        // Hard-denied: search_files, edit_file, write_file, delete_file, run_command
        for blocked in [
            ToolAction::SearchFiles {
                path: ".".into(),
                pattern: "hello".into(),
            },
            ToolAction::EditFile {
                path: "docs/a.md".into(),
                old_len: 1,
                new_len: 1,
            },
            ToolAction::WriteFile {
                path: "docs/new.md".into(),
                bytes: 5,
            },
            ToolAction::DeleteFile {
                path: "docs/a.md".into(),
            },
            ToolAction::RunCommand {
                command: "ls".into(),
            },
        ] {
            let d = policy.evaluate(&blocked).unwrap();
            assert!(
                matches!(d, PermissionDecision::Deny { ref reason } if reason.contains("--notools")),
                "expected Deny for {:?} in --notools mode, got {d:?}",
                blocked
            );
        }
    }

    #[test]
    fn test_no_ikv_full_file_read_cap() {
        let root = TestDir::new("no_ikv_cap");
        let big_file = root.path().join("big.md");
        // 96 KiB (> 64 KiB default MAX_READ_BYTES, < 512 KiB MAX_SHADOW_FILE_BYTES)
        let content = "a".repeat(96 * 1024);
        std::fs::write(&big_file, &content).unwrap();

        // Default 64 KiB cap truncates
        let default_out = super::tools::exec_read_file_text(&big_file, None, None).unwrap();
        assert!(default_out.contains("truncated at 64 KiB"));

        // --no-ikv whole-file cap (MAX_SHADOW_FILE_BYTES = 512 KiB) returns full text intact
        let full_out = super::tools::exec_read_file_text_with_cap(
            &big_file,
            None,
            None,
            MAX_SHADOW_FILE_BYTES as usize,
        )
        .unwrap();
        assert_eq!(full_out.len(), content.len());
        assert!(!full_out.contains("truncated"));
    }

    #[test]
    fn test_ikv_ctx_budget_guard() {
        use super::tui::{check_ikv_ctx_budget, IKV_CTX_RESERVE_TOKS};

        // Fits cleanly with reserve headroom
        assert!(check_ikv_ctx_budget("a.md", 10_000, 100_000, 262_016, false).is_ok());

        // Exact boundary fits
        let max_fit = 262_016 - 240_000 - IKV_CTX_RESERVE_TOKS;
        assert!(check_ikv_ctx_budget("b.md", max_fit, 240_000, 262_016, false).is_ok());

        // Over budget on unread file -> tells model to slice/synthesize (no raw fallback)
        let err_new = check_ikv_ctx_budget("38_big.md", max_fit + 1, 240_000, 262_016, false)
            .unwrap_err();
        assert!(err_new.contains("exceeds remaining context budget"));
        assert!(err_new.contains("start_line/end_line"));

        // Over budget on already-mounted file -> explicitly flags duplicate read
        let err_dup = check_ikv_ctx_budget("34_punching-evil.md", 20_321, 242_000, 262_016, true)
            .unwrap_err();
        assert!(err_dup.contains("already read earlier"));
        assert!(err_dup.contains("final response"));
    }

    #[test]
    fn test_default_kv_bits_is_wht_kv4() {
        assert_eq!(crate::DEFAULT_KV_BITS, 4);
        assert_eq!(
            crate::ikv::kv_bits_to_format(crate::DEFAULT_KV_BITS),
            crate::ikv::KV_FMT_WHT_KV4
        );
        assert_eq!(crate::ikv::kv_bits_to_format(3), crate::ikv::KV_FMT_WHT_K3V2);
        assert_eq!(crate::ikv::kv_bits_to_format(16), crate::ikv::KV_FMT_FP16);
        assert_eq!(
            crate::ikv::kv_bits_to_format(43),
            crate::ikv::KV_FMT_WHT_DELTA43
        );
        assert_eq!(
            crate::ikv::kv_bits_to_format(42),
            crate::ikv::KV_FMT_WHT_DELTA42
        );
        assert_eq!(
            crate::ikv::kv_bits_to_format(32),
            crate::ikv::KV_FMT_WHT_DELTA32
        );
    }

    #[test]
    fn test_session_repeat_read_deduplication_and_edit_invalidation() {
        use super::shadow::read_indexable_file;
        use super::tui::MountedReadTracker;

        let root = TestDir::new("repeat_read_dedup");
        let workdir = root.path().join("ws");
        std::fs::create_dir_all(workdir.join("src")).unwrap();
        let file = workdir.join("src/big.rs");
        std::fs::write(&file, "pub const VERSION: u32 = 1;\n").unwrap();

        let mut tracker = MountedReadTracker::new();
        assert!(tracker.is_empty());

        let (_, _, _, hash_v1) = read_indexable_file(&file, "src/big.rs").unwrap();
        // First read: not yet mounted -> None (proceed with mount)
        assert_eq!(tracker.check_repeat_whole_read("src/big.rs", hash_v1), None);

        // Record whole-file mount (25,000 tok)
        tracker.record_mount("src/big.rs", hash_v1, 25_000);
        assert_eq!(tracker.len(), 1);

        // Unchanged repeat read -> returns exact crisp dedup tool result!
        let dedup = tracker
            .check_repeat_whole_read("src/big.rs", hash_v1)
            .expect("unchanged repeat read must deduplicate");
        assert_eq!(
            dedup,
            "'src/big.rs' (25000 tok) is already mounted verbatim in your current context and unchanged on disk. Refer directly to the copy already in context (or pass start_line/end_line if you want a specific line-numbered slice)."
        );

        // Edit file on disk (same byte length!) -> hash changes -> fresh read allowed!
        exec_edit_file(&file, "VERSION: u32 = 1;", "VERSION: u32 = 2;", false).unwrap();
        let (_, _, _, hash_v2) = read_indexable_file(&file, "src/big.rs").unwrap();
        assert_ne!(hash_v1, hash_v2);
        assert_eq!(
            tracker.check_repeat_whole_read("src/big.rs", hash_v2),
            None,
            "modified file MUST allow fresh read"
        );

        // Updating tracker to hash_v2 re-enables dedup on unchanged v2
        tracker.record_mount("src/big.rs", hash_v2, 25_010);
        assert!(tracker
            .check_repeat_whole_read("src/big.rs", hash_v2)
            .unwrap()
            .contains("25010 tok"));

        // Clearing on /clear or /backend reset removes all tracked entries
        tracker.clear();
        assert!(tracker.is_empty());
        assert_eq!(tracker.check_repeat_whole_read("src/big.rs", hash_v2), None);
    }

    #[test]
    fn test_edit_history_diff_undo_stack_and_shadow_sync() {
        use super::history::{read_previous_contents, EditHistory, EditRecord};
        use super::tools::exec_write_file;

        let root = TestDir::new("edit_hist");
        let workdir = root.path().join("ws");
        let shadow_dir = workdir.join(".shadow-ikv");
        std::fs::create_dir_all(workdir.join("src")).unwrap();
        let existing = workdir.join("src/lib.rs");
        let original = "fn alpha() -> i32 {\n    1\n}\nfn beta() -> i32 {\n    2\n}\n";
        std::fs::write(&existing, original).unwrap();

        let wd_canon = std::fs::canonicalize(&workdir).unwrap();
        let existing_canon = wd_canon.join("src/lib.rs");
        let mut store = ShadowStore::open(wd_canon.clone(), shadow_dir.clone()).unwrap();
        store.scan_workspace().unwrap();
        // Mark src/lib.rs Fresh initially
        let e0 = store.entry("src/lib.rs").unwrap().clone();
        let ikv0 = format!("{:016x}.ikv", e0.fnv1a_hash);
        std::fs::write(shadow_dir.join(&ikv0), b"IKV1_OLD").unwrap();
        store
            .mark_fresh("src/lib.rs", e0.fnv1a_hash, e0.size, e0.mtime_secs, ikv0, 40, 16)
            .unwrap();

        let mut hist = EditHistory::new();
        assert!(hist.is_empty());
        assert!(hist.diff_latest().is_none());
        assert_eq!(hist.undo_latest(Some(&mut store)).unwrap(), None);

        // 1. First edit on existing file
        let prev1 = read_previous_contents(&existing_canon);
        exec_edit_file(&existing_canon, "    1\n", "    10\n", false).unwrap();
        let new1 = read_previous_contents(&existing_canon).unwrap();
        hist.push(EditRecord {
            canonical_path: existing_canon.clone(),
            relative_path: "src/lib.rs".into(),
            tool: "edit_file".into(),
            previous: prev1,
            new: new1.clone(),
        });

        let diff1 = hist.diff_latest().expect("diff for edit 1");
        assert!(diff1.contains("DIFF · src/lib.rs · edit_file"));
        assert!(diff1.contains("-     2 |     1"));
        assert!(diff1.contains("+     2 |     10"));

        // 2. Second mutation: create a brand-new file via write_file
        let new_file = wd_canon.join("src/brand_new.rs");
        let prev2 = read_previous_contents(&new_file);
        assert!(prev2.is_none());
        let new_content = "pub const HI: &str = \"hello\";\n";
        exec_write_file(&new_file, new_content).unwrap();
        store.mark_modified_and_prioritize("src/brand_new.rs").unwrap();
        hist.push(EditRecord {
            canonical_path: new_file.clone(),
            relative_path: "src/brand_new.rs".into(),
            tool: "write_file".into(),
            previous: prev2,
            new: new_content.into(),
        });
        assert_eq!(hist.len(), 2);

        let diff2 = hist.diff_latest().expect("diff for new file");
        assert!(diff2.contains("--- /dev/null"));
        assert!(diff2.contains("+++ b/src/brand_new.rs"));
        assert!(diff2.contains("+     1 | pub const HI: &str = \"hello\";"));

        // 3. Undo top (removes brand_new.rs & notifies ShadowStore via mark_deleted)
        let u2 = hist.undo_latest(Some(&mut store)).unwrap().unwrap();
        assert!(u2.contains("removed newly created src/brand_new.rs"));
        assert!(!new_file.exists());
        assert!(store.entry("src/brand_new.rs").is_none());
        assert_eq!(hist.len(), 1);

        // 4. Undo edit 1 (restores original src/lib.rs atomically & marks Stale + prioritized!)
        let u1 = hist.undo_latest(Some(&mut store)).unwrap().unwrap();
        assert!(u1.contains("restored src/lib.rs"));
        assert_eq!(std::fs::read_to_string(&existing_canon).unwrap(), original);
        assert_eq!(store.entry("src/lib.rs").unwrap().status, ShadowState::Stale);
        assert_eq!(
            store.queue_snapshot().first().map(|s| s.as_str()),
            Some("src/lib.rs")
        );
        assert!(hist.is_empty());

        // 5. Clear empties remaining records
        hist.push(EditRecord {
            canonical_path: existing_canon,
            relative_path: "src/lib.rs".into(),
            tool: "edit_file".into(),
            previous: Some(original.into()),
            new: new1,
        });
        hist.clear();
        assert!(hist.is_empty());
    }
}
