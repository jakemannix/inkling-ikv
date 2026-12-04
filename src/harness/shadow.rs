//! Live `.shadow-ikv/` directory manager, TSV manifest persistence, content-hash staleness
//! tracking, and priority compile queue.

use crate::ikv::{cached_header, fnv1a_bytes, format_file_document};
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

pub const MAX_SHADOW_FILE_BYTES: u64 = 512 * 1024;
const MANIFEST_FILENAME: &str = "manifest.tsv";

const SKIP_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".shadow-ikv",
    "dist",
    "build",
    "__pycache__",
    "venv",
    ".venv",
    ".next",
    ".turbo",
    ".cache",
];

const BINARY_EXTS: &[&str] = &[
    "gguf", "ikv", "imsa", "ilora", "bin", "o", "a", "so", "dylib", "dll", "exe", "wasm", "png",
    "jpg", "jpeg", "gif", "webp", "ico", "bmp", "pdf", "zip", "tar", "gz", "bz2", "xz", "zst",
    "7z", "mp3", "mp4", "mov", "avi", "wav", "flac", "ttf", "otf", "woff", "woff2", "pyc", "class",
    "ds_store",
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShadowState {
    Fresh,
    Stale,
    Queued,
    Compiling { done_tok: usize, total_tok: usize },
    Error(String),
}

impl ShadowState {
    pub fn glyph(&self) -> &'static str {
        match self {
            ShadowState::Fresh => "●",
            ShadowState::Compiling { .. } => "◐",
            ShadowState::Queued => "○",
            ShadowState::Stale => "△",
            ShadowState::Error(_) => "✕",
        }
    }

    fn encode_tsv(&self) -> String {
        match self {
            ShadowState::Fresh => "fresh".to_string(),
            ShadowState::Stale => "stale".to_string(),
            ShadowState::Queued => "queued".to_string(),
            ShadowState::Compiling { .. } => "queued".to_string(), // never persist transient Compiling
            ShadowState::Error(msg) => format!("error:{}", sanitize_tsv_field(msg)),
        }
    }

    fn decode_tsv(s: &str) -> Self {
        match s {
            "fresh" => ShadowState::Fresh,
            "stale" => ShadowState::Stale,
            "queued" => ShadowState::Queued,
            other => {
                if let Some(rest) = other.strip_prefix("error:") {
                    ShadowState::Error(rest.to_string())
                } else {
                    ShadowState::Queued
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct ShadowEntry {
    pub rel_path: String,
    pub size: u64,
    pub mtime_secs: u64,
    pub fnv1a_hash: u64,
    pub ikv_filename: String,
    pub tokens: usize,
    pub disk_bytes: u64,
    pub status: ShadowState,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ShadowStats {
    pub total: usize,
    pub fresh: usize,
    pub stale: usize,
    pub queued: usize,
    pub compiling: usize,
    pub errors: usize,
    pub total_ikv_bytes: u64,
}

pub struct ShadowStore {
    workdir_canon: PathBuf,
    shadow_dir: PathBuf,
    entries: BTreeMap<String, ShadowEntry>,
    queue: VecDeque<String>,
}

fn sanitize_tsv_field(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '\t' | '\n' | '\r' => ' ',
            other => other,
        })
        .collect()
}

fn is_binary_ext(p: &Path) -> bool {
    let Some(ext) = p.extension().and_then(|s| s.to_str()) else {
        return false;
    };
    let lower = ext.to_ascii_lowercase();
    BINARY_EXTS.iter().any(|&e| e == lower)
}

fn file_mtime_secs(meta: &std::fs::Metadata) -> u64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Read a candidate workspace file if it is UTF-8 text, <= 512 KiB, non-empty, and contains no NUL bytes.
/// Returns `Some((text, size, mtime_secs, content_hash))` where `content_hash` matches the canonical
/// `// === FILE: <rel_path> ===` document hash stored in `.ikv` headers.
pub fn read_indexable_file(
    abs_path: &Path,
    rel_path: &str,
) -> Option<(String, u64, u64, u64)> {
    let meta = std::fs::metadata(abs_path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let size = meta.len();
    if size == 0 || size > MAX_SHADOW_FILE_BYTES {
        return None;
    }
    let bytes = std::fs::read(abs_path).ok()?;
    let probe = &bytes[..bytes.len().min(8192)];
    if probe.contains(&0) {
        return None;
    }
    let text = String::from_utf8(bytes).ok()?;
    let doc = format_file_document(rel_path, &text);
    let hash = fnv1a_bytes(doc.as_bytes());
    let mtime = file_mtime_secs(&meta);
    Some((text, size, mtime, hash))
}

impl ShadowStore {
    pub fn open(workdir_canon: PathBuf, shadow_dir: PathBuf) -> Result<Self, String> {
        std::fs::create_dir_all(&shadow_dir)
            .map_err(|e| format!("create shadow dir {}: {e}", shadow_dir.display()))?;
        let mut store = Self {
            workdir_canon,
            shadow_dir,
            entries: BTreeMap::new(),
            queue: VecDeque::new(),
        };
        store.load_manifest()?;
        Ok(store)
    }

    pub fn manifest_path(&self) -> PathBuf {
        self.shadow_dir.join(MANIFEST_FILENAME)
    }

    pub fn shadow_dir(&self) -> &Path {
        &self.shadow_dir
    }

    pub fn workdir(&self) -> &Path {
        &self.workdir_canon
    }

    pub fn load_manifest(&mut self) -> Result<(), String> {
        let p = self.manifest_path();
        if !p.exists() {
            return Ok(());
        }
        let raw = std::fs::read_to_string(&p)
            .map_err(|e| format!("read manifest {}: {e}", p.display()))?;
        self.entries.clear();
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = trimmed.split('\t').collect();
            if cols.len() < 8 {
                continue;
            }
            let rel_path = cols[0].to_string();
            let size = cols[1].parse::<u64>().unwrap_or(0);
            let mtime_secs = cols[2].parse::<u64>().unwrap_or(0);
            let fnv1a_hash = u64::from_str_radix(cols[3].trim_start_matches("0x"), 16)
                .or_else(|_| cols[3].parse::<u64>())
                .unwrap_or(0);
            let ikv_filename = cols[4].to_string();
            let tokens = cols[5].parse::<usize>().unwrap_or(0);
            let disk_bytes = cols[6].parse::<u64>().unwrap_or(0);
            let mut status = ShadowState::decode_tsv(cols[7]);
            // Retry previous ctx-limit pack errors once on startup in case the user launched with a larger `-c`.
            if let ShadowState::Error(msg) = &status {
                if msg.contains("> ctx ") {
                    status = ShadowState::Queued;
                }
            }
            self.entries.insert(
                rel_path.clone(),
                ShadowEntry {
                    rel_path,
                    size,
                    mtime_secs,
                    fnv1a_hash,
                    ikv_filename,
                    tokens,
                    disk_bytes,
                    status,
                },
            );
        }
        Ok(())
    }

    pub fn save_manifest(&self) -> Result<(), String> {
        std::fs::create_dir_all(&self.shadow_dir)
            .map_err(|e| format!("create shadow dir {}: {e}", self.shadow_dir.display()))?;
        let mut out = String::from(
            "# rel_path\tsize\tmtime_secs\tfnv1a_hash\tikv_filename\ttokens\tdisk_bytes\tstatus\n",
        );
        for e in self.entries.values() {
            out.push_str(&format!(
                "{}\t{}\t{}\t0x{:016x}\t{}\t{}\t{}\t{}\n",
                sanitize_tsv_field(&e.rel_path),
                e.size,
                e.mtime_secs,
                e.fnv1a_hash,
                sanitize_tsv_field(&e.ikv_filename),
                e.tokens,
                e.disk_bytes,
                e.status.encode_tsv(),
            ));
        }
        let target = self.manifest_path();
        let tmp = self
            .shadow_dir
            .join(format!("{MANIFEST_FILENAME}.tmp.{}", std::process::id()));
        std::fs::write(&tmp, out.as_bytes())
            .map_err(|e| format!("write manifest tmp {}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, &target).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("rename manifest {} -> {}: {e}", tmp.display(), target.display())
        })?;
        Ok(())
    }

    fn walk_workspace(&self, dir: &Path, out: &mut Vec<(String, PathBuf)>) {
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        let mut items: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|x| x.path())).collect();
        items.sort();

        for path in items {
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            // Skip hidden files/dirs (including .git, .shadow-ikv, .venv, .DS_Store, etc.)
            if name.starts_with('.') {
                continue;
            }
            if SKIP_DIRS.iter().any(|&d| d == name) {
                continue;
            }
            let Ok(meta) = std::fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                // Skip symlinks to prevent directory loops and workspace escapes.
                continue;
            }
            if path == self.shadow_dir {
                continue;
            }
            if meta.is_dir() {
                self.walk_workspace(&path, out);
            } else if meta.is_file() && !is_binary_ext(&path) {
                if let Ok(rel) = path.strip_prefix(&self.workdir_canon) {
                    let rel_s = rel.to_string_lossy().replace('\\', "/");
                    out.push((rel_s, path));
                }
            }
        }
    }

    /// Scan `workdir_canon`, reconcile against loaded manifest, detect stale hashes,
    /// clean removed files, and enqueue non-fresh files.
    pub fn scan_workspace(&mut self) -> Result<ShadowStats, String> {
        let mut discovered = Vec::new();
        self.walk_workspace(&self.workdir_canon, &mut discovered);

        let mut seen: HashSet<String> = HashSet::with_capacity(discovered.len());
        let mut stale_to_front: Vec<String> = Vec::new();
        let mut queued_to_back: Vec<String> = Vec::new();

        for (rel, abs) in discovered {
            let Some((_text, size, mtime_secs, hash)) = read_indexable_file(&abs, &rel) else {
                continue;
            };
            seen.insert(rel.clone());

            // A separate pack-list process can publish while this session owns the manifest.
            if !self.entries.get(&rel).is_some_and(|e| e.status == ShadowState::Fresh && e.fnv1a_hash == hash) {
                let filename = format!("{hash:016x}.ikv");
                if let Some((h, disk_bytes)) = cached_header(&self.shadow_dir.join(&filename), hash, &rel) {
                    self.entries.insert(rel.clone(), ShadowEntry {
                        rel_path: rel, size, mtime_secs, fnv1a_hash: hash, ikv_filename: filename,
                        tokens: h.n_tokens as usize, disk_bytes, status: ShadowState::Fresh,
                    });
                    continue;
                }
            }
            if let Some(existing) = self.entries.get_mut(&rel) {
                let ikv_exists = !existing.ikv_filename.is_empty()
                    && self.shadow_dir.join(&existing.ikv_filename).is_file();
                if existing.fnv1a_hash == hash && existing.status == ShadowState::Fresh && ikv_exists
                {
                    existing.size = size;
                    existing.mtime_secs = mtime_secs;
                } else if existing.fnv1a_hash != hash {
                    let was_fresh = existing.status == ShadowState::Fresh || ikv_exists;
                    existing.size = size;
                    existing.mtime_secs = mtime_secs;
                    existing.fnv1a_hash = hash;
                    if was_fresh {
                        existing.status = ShadowState::Stale;
                        stale_to_front.push(rel);
                    } else if !matches!(existing.status, ShadowState::Compiling { .. }) {
                        existing.status = ShadowState::Queued;
                        queued_to_back.push(rel);
                    }
                } else if matches!(existing.status, ShadowState::Fresh) && !ikv_exists {
                    existing.status = ShadowState::Queued;
                    existing.ikv_filename.clear();
                    existing.tokens = 0;
                    existing.disk_bytes = 0;
                    queued_to_back.push(rel);
                } else if matches!(existing.status, ShadowState::Stale) {
                    stale_to_front.push(rel);
                } else if matches!(existing.status, ShadowState::Queued) {
                    queued_to_back.push(rel);
                }
            } else {
                self.entries.insert(
                    rel.clone(),
                    ShadowEntry {
                        rel_path: rel.clone(),
                        size,
                        mtime_secs,
                        fnv1a_hash: hash,
                        ikv_filename: String::new(),
                        tokens: 0,
                        disk_bytes: 0,
                        status: ShadowState::Queued,
                    },
                );
                queued_to_back.push(rel);
            }
        }

        // Remove entries whose files disappeared from disk (and clean up orphaned `.ikv` files).
        let removed: Vec<(String, String)> = self
            .entries
            .iter()
            .filter(|(k, _)| !seen.contains(*k))
            .map(|(k, v)| (k.clone(), v.ikv_filename.clone()))
            .collect();
        for (rel, old_ikv) in removed {
            self.entries.remove(&rel);
            self.queue.retain(|q| q != &rel);
            self.cleanup_orphan_ikv(&old_ikv);
        }

        for rel in queued_to_back {
            if !self.queue.iter().any(|q| q == &rel) {
                self.queue.push_back(rel);
            }
        }
        for rel in stale_to_front.into_iter().rev() {
            self.bump_priority(&rel);
        }

        self.save_manifest()?;
        Ok(self.stats())
    }

    fn cleanup_orphan_ikv(&self, ikv_filename: &str) {
        if ikv_filename.is_empty() {
            return;
        }
        if std::env::var("INK_SHARED_SHADOW").ok().as_deref() == Some("1") {
            return;
        }
        let still_referenced = self
            .entries
            .values()
            .any(|e| e.ikv_filename == ikv_filename);
        if !still_referenced {
            let _ = std::fs::remove_file(self.shadow_dir.join(ikv_filename));
        }
    }

    /// Push `rel_path` to the very front of the compile queue (deduplicating).
    pub fn bump_priority(&mut self, rel_path: &str) {
        self.queue.retain(|q| q != rel_path);
        self.queue.push_front(rel_path.to_string());
    }

    /// Immediately mark `rel_path` as `Stale` (or `Queued` if brand new) after `edit_file` /
    /// `write_file` and bump it to the front of the compile queue!
    pub fn mark_modified_and_prioritize(&mut self, rel_path: &str) -> Result<(), String> {
        let abs = self.workdir_canon.join(rel_path);
        let Some((_text, size, mtime_secs, hash)) = read_indexable_file(&abs, rel_path) else {
            // File became empty, binary, or > 512 KiB: remove from shadow tracking.
            return self.mark_deleted(rel_path);
        };

        if let Some(e) = self.entries.get_mut(rel_path) {
            e.size = size;
            e.mtime_secs = mtime_secs;
            e.fnv1a_hash = hash;
            e.status = ShadowState::Stale;
        } else {
            self.entries.insert(
                rel_path.to_string(),
                ShadowEntry {
                    rel_path: rel_path.to_string(),
                    size,
                    mtime_secs,
                    fnv1a_hash: hash,
                    ikv_filename: String::new(),
                    tokens: 0,
                    disk_bytes: 0,
                    status: ShadowState::Stale,
                },
            );
        }
        self.bump_priority(rel_path);
        self.save_manifest()
    }

    pub fn mark_deleted(&mut self, rel_path: &str) -> Result<(), String> {
        self.queue.retain(|q| q != rel_path);
        if let Some(old) = self.entries.remove(rel_path) {
            self.cleanup_orphan_ikv(&old.ikv_filename);
        }
        self.save_manifest()
    }

    /// Pop the highest-priority pending/stale file from the compile queue.
    pub fn pop_next_compile(&mut self) -> Option<ShadowEntry> {
        while let Some(rel) = self.queue.pop_front() {
            if let Some(entry) = self.entries.get(&rel) {
                match entry.status {
                    ShadowState::Stale | ShadowState::Queued => {
                        return Some(entry.clone());
                    }
                    ShadowState::Fresh | ShadowState::Compiling { .. } | ShadowState::Error(_) => {}
                }
            }
        }
        None
    }

    pub fn mark_compiling(&mut self, rel_path: &str, done_tok: usize, total_tok: usize) {
        if let Some(e) = self.entries.get_mut(rel_path) {
            e.status = ShadowState::Compiling {
                done_tok,
                total_tok,
            };
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mark_fresh(
        &mut self,
        rel_path: &str,
        fnv1a_hash: u64,
        size: u64,
        mtime_secs: u64,
        ikv_filename: String,
        tokens: usize,
        disk_bytes: u64,
    ) -> Result<(), String> {
        let old_ikv = self
            .entries
            .get(rel_path)
            .map(|e| e.ikv_filename.clone())
            .unwrap_or_default();

        self.entries.insert(
            rel_path.to_string(),
            ShadowEntry {
                rel_path: rel_path.to_string(),
                size,
                mtime_secs,
                fnv1a_hash,
                ikv_filename: ikv_filename.clone(),
                tokens,
                disk_bytes,
                status: ShadowState::Fresh,
            },
        );
        self.queue.retain(|q| q != rel_path);
        if old_ikv != ikv_filename {
            self.cleanup_orphan_ikv(&old_ikv);
        }
        self.save_manifest()
    }

    pub fn mark_requeued(&mut self, rel_path: &str, was_stale: bool) {
        if let Some(e) = self.entries.get_mut(rel_path) {
            e.status = if was_stale {
                ShadowState::Stale
            } else {
                ShadowState::Queued
            };
            self.bump_priority(rel_path);
        }
    }

    pub fn mark_error(&mut self, rel_path: &str, msg: String) -> Result<(), String> {
        if let Some(e) = self.entries.get_mut(rel_path) {
            e.status = ShadowState::Error(msg);
        }
        self.queue.retain(|q| q != rel_path);
        self.save_manifest()
    }

    /// Re-enqueue all non-fresh files (including previously errored files if requested).
    pub fn enqueue_all_pending(&mut self, retry_errors: bool) {
        let keys: Vec<String> = self
            .entries
            .iter()
            .filter_map(|(k, v)| match v.status {
                ShadowState::Stale | ShadowState::Queued => Some(k.clone()),
                ShadowState::Error(_) if retry_errors => Some(k.clone()),
                _ => None,
            })
            .collect();
        for k in keys {
            if let Some(e) = self.entries.get_mut(&k) {
                if matches!(e.status, ShadowState::Error(_)) {
                    e.status = ShadowState::Queued;
                }
            }
            if !self.queue.iter().any(|q| q == &k) {
                self.queue.push_back(k);
            }
        }
    }

    /// Check if `rel_path` currently has a **verified fresh** `.ikv` cartridge on disk.
    /// Re-hashes the file on disk to guarantee we NEVER mount a stale cartridge!
    /// If the file changed on disk, immediately marks it `Stale` & bumps priority.
    pub fn fresh_ikv_for(&mut self, rel_path: &str) -> Option<(PathBuf, usize, u64)> {
        let abs = self.workdir_canon.join(rel_path);
        let (_text, _size, _mtime, cur_hash) = read_indexable_file(&abs, rel_path)?;
        let hit = self.entries.get(rel_path).and_then(|entry| {
            if entry.status == ShadowState::Fresh
                && entry.fnv1a_hash == cur_hash
                && !entry.ikv_filename.is_empty()
            {
                let p = self.shadow_dir.join(&entry.ikv_filename);
                if p.is_file() {
                    Some((p, entry.tokens, entry.disk_bytes))
                } else {
                    None
                }
            } else {
                None
            }
        });
        if hit.is_some() {
            return hit;
        }
        let external = self.shadow_dir.join(format!("{cur_hash:016x}.ikv"));
        if let Some((header, bytes)) = cached_header(&external, cur_hash, rel_path) {
            return Some((external, header.n_tokens as usize, bytes));
        }
        if !self.entries.contains_key(rel_path) { return None; }
        // Not fresh -> ensure tracked & prioritized for background compilation!
        let _ = self.mark_modified_and_prioritize(rel_path);
        None
    }

    /// Return the path to a previously compiled `.ikv` cartridge for `rel_path` if it still
    /// exists on disk (used by incremental edit-diff patching when recompiling a `Stale` file).
    pub fn previous_ikv_path(&self, rel_path: &str) -> Option<PathBuf> {
        let entry = self.entries.get(rel_path)?;
        if entry.ikv_filename.is_empty() {
            return None;
        }
        let p = self.shadow_dir.join(&entry.ikv_filename);
        if p.is_file() { Some(p) } else { None }
    }

    #[cfg(test)]
    pub fn entry(&self, rel_path: &str) -> Option<&ShadowEntry> {
        self.entries.get(rel_path)
    }

    pub fn entries_snapshot(&self) -> Vec<ShadowEntry> {
        self.entries.values().cloned().collect()
    }

    pub fn queue_snapshot(&self) -> Vec<String> {
        self.queue.iter().cloned().collect()
    }

    pub fn stats(&self) -> ShadowStats {
        let mut s = ShadowStats::default();
        for e in self.entries.values() {
            s.total += 1;
            match e.status {
                ShadowState::Fresh => {
                    s.fresh += 1;
                    s.total_ikv_bytes += e.disk_bytes;
                }
                ShadowState::Stale => s.stale += 1,
                ShadowState::Queued => s.queued += 1,
                ShadowState::Compiling { .. } => s.compiling += 1,
                ShadowState::Error(_) => s.errors += 1,
            }
        }
        s
    }
}
