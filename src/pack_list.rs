//! One-pass offline packing into a live workspace's content-addressed cartridge directory.
//! Only publish cartridges; the interactive session owns its manifest and queue.
use crate::ikv::{
    cached_header, fnv1a_bytes, format_file_document, kv_bits_to_format, pack_tokens_to_ikv,
};
use crate::Opts;
use inkling::{engine::Engine, tokenizer::Tokenizer};
use std::{
    error::Error,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

pub fn run(o: &Opts) -> Result<(), Box<dyn Error>> {
    let root = fs::canonicalize(&o.dir)?;
    let shadow = o
        .shadow_dir
        .as_ref()
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join(".shadow-ikv"));
    let list = fs::read_to_string(&o.in_path)?;
    let paths: Vec<_> = list.lines().filter(|p| !p.is_empty()).collect();
    if paths.is_empty() {
        return Err("empty source list".into());
    }
    let ctx = if o.ctx_set { o.ctx } else { 262016 };
    if !(128..=262016).contains(&ctx) {
        return Err("pack-list context must be 128..262016".into());
    }
    fs::create_dir_all(&shadow)?;
    let eng = Engine::load(&crate::ensure_model_for_run(o), ctx);
    let tk = Tokenizer::load(&eng.g);
    let codec = kv_bits_to_format(o.kv_bits);
    let start = Instant::now();
    let mut total_tokens = 0usize;
    let mut errors = 0usize;
    for (idx, rel) in paths.iter().enumerate() {
        match pack_file(&eng, &tk, &root, &shadow, rel, codec) {
            Ok(n) => total_tokens += n,
            Err(e) => {
                eprintln!("ERROR\t{rel}\t{e}");
                errors += 1;
            }
        }
        println!(
            "PROGRESS\t{}/{} files\t{} tokens\t{} errors\t{:.0}s elapsed\t{}",
            idx + 1,
            paths.len(),
            total_tokens,
            errors,
            start.elapsed().as_secs_f64(),
            rel
        );
    }
    if errors > 0 {
        return Err(format!("{errors} source files failed; rerun to resume").into());
    }
    Ok(())
}

fn pack_file(
    eng: &Engine,
    tk: &Tokenizer,
    root: &Path,
    shadow: &Path,
    rel: &str,
    codec: u32,
) -> Result<usize, Box<dyn Error>> {
    let path = root.join(rel);
    if Path::new(rel).is_absolute() || !path.starts_with(root) || fs::canonicalize(&path)? != path {
        return Err(
            "expected a repository-relative regular file without symlinks or traversal".into(),
        );
    }
    if !path.is_file() {
        return Err("not a regular file".into());
    }
    let text = fs::read_to_string(path)?;
    if text.is_empty() || text.as_bytes().contains(&0) {
        return Err("expected nonempty UTF-8 text".into());
    }
    let doc = format_file_document(rel, &text);
    let hash = fnv1a_bytes(doc.as_bytes());
    let tokens = tk.encode(&doc, false);
    // For documents that cannot fit in the dense pack context, keep independently
    // readable pieces. The log records half-open offsets into the canonical document.
    let split = tokens.len() > eng.max_ctx - 64;
    let chunk = if split {
        (eng.max_ctx - 64).min(32768)
    } else {
        tokens.len()
    };
    for (i, part) in tokens.chunks(chunk).enumerate() {
        let first = i * chunk;
        let end = first + part.len();
        let (name, file) = if split {
            (
                format!("{rel} [tokens {first}..{end}]"),
                format!("parts/{hash:016x}.{first}-{end}.ikv"),
            )
        } else {
            (rel.to_string(), format!("{hash:016x}.ikv"))
        };
        let out = shadow.join(&file);
        let cached = cached_header(&out, hash, &name).is_some_and(|(h, _)| {
            h.n_tokens == part.len() as u64
                && h.kv_format == codec
                && h.model_vocab as usize == eng.n_vocab
        });
        if !cached {
            pack_tokens_to_ikv(
                eng,
                tk,
                part,
                &name,
                hash,
                out.to_str().ok_or("non-UTF8 output path")?,
                codec,
                true,
            )?;
        }
        println!(
            "{}\t{rel}\t{first}\t{end}\t{file}",
            if cached { "CACHED" } else { "PACKED" }
        );
    }
    Ok(tokens.len())
}
