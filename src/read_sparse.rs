//! `inkling-ikv read --sparse`: mount cartridges into the Kv256k-Sparse pool (up to 256K tokens of context) and answer.
//! The pool is set up as the harness sets it up (`harness/worker.rs`, `init_sparse_backend`), so the numbers are those
//! of a `tui` session with the same context length. With `INK_GPU_PROF=1` (CUDA / ROCm) the time per kernel of each
//! phase is printed.

use std::io::Write;
use std::time::Instant;

use inkling::engine::Engine;
use inkling::kv256k::{DuoHeadConfig, Kv256kConfig, Kv256kPool, Kv256kSession};
use inkling::tokenizer::Tokenizer;

use crate::harness::worker::{resolve_sparse_page_toks, resolve_sparse_top_k};
use crate::ikv::{ikv_direct_mount, prefill_chunks, stitch_ikv_into_kv256k, stitch_ikv_slice_kv256k, MountedIkv};

#[allow(clippy::too_many_arguments)]
pub fn run_kv_read_sparse(
    eng: &Engine,
    tk: &Tokenizer,
    ikv_paths: &[String],
    system_prompt: &str,
    question: &str,
    max_new: usize,
    sparse_ctx: usize,
    pool_bits: u32,
    top_k_pages: usize,
) -> Result<(), String> {
    if !eng.hgemm {
        return Err("Kv256k-Sparse requires the validated fp16 tensor path".to_string());
    }
    let t_open = Instant::now();
    let mut cartridges = Vec::with_capacity(ikv_paths.len());
    for p in ikv_paths {
        let m = MountedIkv::open(p)?;
        m.validate_for_engine(eng)?;
        cartridges.push(m);
    }
    let open_ms = t_open.elapsed().as_secs_f64() * 1e3;

    let sys_text = if system_prompt.is_empty() {
        "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|><|message_user|><|content_text|>".to_string()
    } else {
        format!(
            "<|message_system|><|content_text|>{system_prompt}<|end_message|>\
             <|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>\
             <|message_user|><|content_text|>"
        )
    };
    let q_text = format!("\n{question}<|end_message|>");
    let sys_toks = tk.encode(&sys_text, true);
    let q_toks = tk.encode(&q_text, true);
    let mounted: usize = cartridges.iter().map(|c| c.n_tokens()).sum();
    let total_prompt = sys_toks.len() + mounted + q_toks.len();
    if total_prompt + max_new + 64 >= sparse_ctx {
        return Err(format!("{total_prompt} prompt tokens + {max_new} new tokens do not fit into -c {sparse_ctx}"));
    }

    // the pool of a harness session with this context length
    let pt = resolve_sparse_page_toks(sparse_ctx);
    let bits = if pool_bits == 3 { 3u32 } else { 4u32 };
    let top_k = resolve_sparse_top_k(top_k_pages, pt);
    let n_pages = sparse_ctx.div_ceil(pt) + 8;
    let hot_pages = crate::harness::worker::sparse_hot_pages(n_pages);
    let cfg = Kv256kConfig {
        max_active_batch: 1,
        max_ctx: sparse_ctx,
        page_toks: pt,
        kv_bits: bits,
        top_k_pages: top_k,
        use_centroids: true,
        use_wht2_sketch: true,
        use_tiered_swa: true,
        swa_inner_fp16: false,
        use_dc_mean: true,
        duo: DuoHeadConfig::all_retrieval(),
        max_mem_bytes: crate::harness::worker::sparse_pool_max_mem(sparse_ctx, pool_bits),
        sum_pool_pages: n_pages,
        hot_full_pages: hot_pages,
        chunk_cap: 256,
    };
    let chunk_cap = cfg.chunk_cap;
    let mut pool = Kv256kPool::try_new(eng, cfg)?;
    if std::env::var("INK_IKV_POOL_HASH").is_ok() {
        use inkling::metal::MTLBuffer;
        let mib = |b: usize| b as f64 / 1048576.0;
        let (c, sc, su) = (pool.kv_comp.length(), pool.kv_scales.length(), pool.kv_sum.length());
        eprintln!("[ikv-read-sparse] pool memory: {:.0} MiB used of a limit of {:.0} | packed K/V {:.0}, scales {:.0}, page summaries {:.0}, everything else {:.0}",
                  mib(pool.mem.used_bytes), mib(pool.mem.max_bytes), mib(c), mib(sc), mib(su), mib(pool.mem.used_bytes.saturating_sub(c + sc + su)));
    }
    let mut sess = Kv256kSession::new(0);
    let max_pinned = (top_k / 2).max(4);

    // 1. system prompt: dense prefill, then into the pool
    eng.gpu.prof_mark("");
    let t_sys = Instant::now();
    let prev_tail = eng.tail.get();
    eng.tail.set(false);
    eng.reset();
    eng.reserve(sys_toks.len().max(64) + 64, false);
    prefill_chunks(eng, &sys_toks, 0, false);
    eng.release_batch();
    eng.tail.set(prev_tail);
    pool.calibrate_dc_mean_from_engine(sys_toks.len());
    pool.load_session_from_engine(&mut sess, sys_toks.len(), 0)?;
    eng.shrink_kv();
    sess.pin_pos_range_capped(0, (2 * pt).min(sys_toks.len()), pt, max_pinned);
    let sys_ms = t_sys.elapsed().as_secs_f64() * 1e3;
    eng.gpu.prof_mark("read --sparse: system prompt");

    // INK_IKV_BENCH_DECODE=1: what the CPU alone needs to decode the full-attention K/V of every cartridge into
    // ordinary memory (no GPU buffer involved); the difference to the mount below is copies and GPU work
    if std::env::var("INK_IKV_BENCH_DECODE").is_ok() {
        let t0 = Instant::now();
        let mut elems = 0usize;
        for cart in &cartridges {
            let (k, v, _, _) = cart.decode_full_kv_range(0, cart.n_tokens())?;
            elems += k.len() + v.len();
        }
        let dt = t0.elapsed().as_secs_f64();
        eprintln!("[ikv-read-sparse] CPU decode alone: {:.2} s for {} cartridges ({:.2} GiB of fp16 K/V, {:.2} GiB/s)",
                  dt, cartridges.len(), elems as f64 * 2.0 / (1u64 << 30) as f64, elems as f64 * 2.0 / (1u64 << 30) as f64 / dt);
    }

    // 2. cartridges. The sliding-window layers see the last EXT tokens only, and the question follows the last
    // cartridge: a cartridge that ends before that window gets its full-attention K/V mounted and nothing else (its
    // sliding-window tail and conv state would be overwritten by the cartridges after it). INK_IKV_SWA_ALL=1 mounts
    // every cartridge completely, as a session that generates between mounts has to.
    let t_mount = Instant::now();
    let mut disk_bytes = 0u64;
    let window_start = (sys_toks.len() + mounted).saturating_sub(inkling::engine::EXT);
    let swa_all = std::env::var("INK_IKV_SWA_ALL").is_ok();
    let mut swa_skipped = 0usize;
    // the engine's K/V buffers are the scratch space of a mount: sized once for the largest cartridge and kept for
    // the whole loop (each stitch call would otherwise allocate them and give them back)
    // (a cartridge whose pages the pool reads from the file needs none of it)
    let max_len = cartridges.iter().filter(|c| !ikv_direct_mount(&pool, c)).map(|c| c.n_tokens()).max().unwrap_or(0);
    eng.reserve(max_len.max(inkling::engine::EXT).min(crate::ikv::mount_scratch_limit(eng)), false);
    eng.kv_hold.set(true);
    for cart in &cartridges {
        let start = sess.pos;
        if swa_all || start + cart.n_tokens() > window_start {
            stitch_ikv_into_kv256k(eng, &mut pool, &mut sess, cart)?;
        } else {
            stitch_ikv_slice_kv256k(eng, &mut pool, &mut sess, cart, 0, cart.n_tokens(), false)?;
            swa_skipped += 1;
        }
        disk_bytes += cart.file_bytes;
        let pin_start = start.saturating_sub(16);
        sess.pin_pos_range_capped(pin_start, (start + 128).min(sess.pos).saturating_sub(pin_start), pt, max_pinned);
    }
    eng.kv_hold.set(false);
    eng.shrink_kv();
    let mount_ms = t_mount.elapsed().as_secs_f64() * 1e3;
    eng.gpu.prof_mark("read --sparse: mount");
    // INK_IKV_POOL_HASH=1: a hash of the pool's packed K/V and of its scales after the mount (to compare two ways
    // of mounting bit for bit)
    if std::env::var("INK_IKV_POOL_HASH").is_ok() {
        let hash = |b: &inkling::metal::Buf| {
            use inkling::metal::MTLBuffer;
            let n = b.length();
            let mut v = vec![0u8; n];
            eng.gpu.read(b, 0, &mut v);
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for c in v.chunks_exact(8) { h = (h ^ u64::from_le_bytes(c.try_into().unwrap())).wrapping_mul(0x0000_0100_0000_01b3); }
            (h, n)
        };
        let (hc, nc) = hash(&pool.kv_comp);
        let (hs, ns) = hash(&pool.kv_scales);
        eprintln!("[ikv-read-sparse] pool after the mount: packed K/V {hc:016x} ({nc} bytes), scales {hs:016x} ({ns} bytes)");
        eprintln!("[ikv-read-sparse] sliding window after the mount: inner {:016x}, inner scales {:016x}, outer {:016x}, outer scales {:016x}, conv state {:016x}",
                  hash(&pool.swa_inner).0, hash(&pool.swa_inner_sc).0, hash(&pool.swa_outer_comp).0, hash(&pool.swa_outer_sc).0, hash(&pool.cs_pool_hcs).0);
    }

    // INK_IKV_POOL_DUMP=dir: the same buffers as files, to find where two ways of mounting differ
    // (run once with INK_IKV_GPU_DECODE=0 and once without, into two directories; then `cmp -l a/kv_comp.bin
    // b/kv_comp.bin | head` gives the offsets and the bytes)
    if let Ok(dir) = std::env::var("INK_IKV_POOL_DUMP") {
        use inkling::metal::MTLBuffer;
        std::fs::create_dir_all(&dir).map_err(|e| format!("{dir}: {e}"))?;
        for (name, b) in [("kv_comp", &pool.kv_comp), ("kv_scales", &pool.kv_scales), ("swa_inner", &pool.swa_inner), ("swa_inner_sc", &pool.swa_inner_sc),
                          ("swa_outer_comp", &pool.swa_outer_comp), ("swa_outer_sc", &pool.swa_outer_sc), ("cs_pool", &pool.cs_pool_hcs)] {
            let mut v = vec![0u8; b.length()];
            eng.gpu.read(b, 0, &mut v);
            std::fs::write(format!("{dir}/{name}.bin"), &v).map_err(|e| format!("{dir}/{name}.bin: {e}"))?;
        }
        eprintln!("[ikv-read-sparse] pool buffers written to {dir}/ (page size of the packed K/V: {} tokens, {} bytes per K/V pair)",
                  pool.cfg.page_toks, inkling::kv256k::kv_pair_payload_bytes(pool.cfg.kv_bits));
    }

    // 3. question
    let t_q = Instant::now();
    if q_toks.len() > 1 {
        pool.prefill_append_chunked(&mut sess, &q_toks[..q_toks.len() - 1], chunk_cap)?;
    }
    let mut tok = pool.step_one(&mut sess, q_toks[q_toks.len() - 1], true)?;
    let q_ms = t_q.elapsed().as_secs_f64() * 1e3;
    eng.gpu.prof_mark("read --sparse: question");

    // 4. answer (greedy)
    let ctx_at_first = sess.pos;
    let t_gen = Instant::now();
    let mut n = 1usize;
    let mut out = std::io::stdout();
    let mut text: Vec<u32> = Vec::new();
    while tok != tk.eos && n < max_new {
        text.push(tok);
        tok = pool.step_one(&mut sess, tok, true)?;
        n += 1;
    }
    let gen_s = t_gen.elapsed().as_secs_f64();
    eng.gpu.prof_mark("read --sparse: decode");
    let bytes: Vec<u8> = text.iter().flat_map(|&t| tk.decode_bytes(t)).collect();
    let _ = writeln!(out, "{}", String::from_utf8_lossy(&bytes));

    eprintln!(
        "\n[ikv-read-sparse] pool: ctx {sparse_ctx}, {pt}-token pages, top-{top_k} pages, WHT-{} | {} cartridge{} ({mounted} tok, {:.1} MiB on disk; {swa_skipped} mounted without their sliding-window tail)",
        if bits == 4 { "KV4" } else { "K3V2" },
        cartridges.len(),
        if cartridges.len() == 1 { "" } else { "s" },
        disk_bytes as f64 / 1048576.0
    );
    eprintln!(
        "[ikv-read-sparse] TTFT {:.1} ms: open {:.1} | system ({} tok) {:.1} | mount {:.1} ({:.0} tok/s) | question ({} tok) {:.1}",
        open_ms + sys_ms + mount_ms + q_ms,
        open_ms,
        sys_toks.len(),
        sys_ms,
        mount_ms,
        mounted as f64 / (mount_ms / 1e3).max(1e-9),
        q_toks.len(),
        q_ms
    );
    eprintln!(
        "[ikv-read-sparse] decode at {ctx_at_first} tokens of context: {} tok in {:.1} ms = {:.1} tok/s",
        n - 1,
        gen_s * 1e3,
        (n - 1) as f64 / gen_s.max(1e-9)
    );
    Ok(())
}
