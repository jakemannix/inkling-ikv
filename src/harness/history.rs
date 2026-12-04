//! In-memory edit history & undo system for the TUI harness.
//!
//! Maintains a LIFO stack of [`EditRecord`]s — one per successful `edit_file` / `write_file` tool
//! execution — plus readable unified/line-numbered diff formatting and atomic undo restore.
//! Zero external dependencies.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static UNDO_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// One recorded `edit_file` / `write_file` mutation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EditRecord {
    pub canonical_path: PathBuf,
    pub relative_path: String,
    pub tool: String,
    /// Previous contents (`None` = file did not exist before this edit).
    pub previous: Option<String>,
    /// New contents after the edit.
    pub new: String,
}

/// LIFO stack of recorded workspace mutations, cleared on `/clear`.
#[derive(Clone, Debug, Default)]
pub struct EditHistory {
    records: Vec<EditRecord>,
}

impl EditHistory {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, record: EditRecord) {
        self.records.push(record);
    }

    pub fn clear(&mut self) {
        self.records.clear();
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Format a readable diff for the most recent edit, or return an informative message if empty.
    pub fn diff_latest(&self) -> Option<String> {
        self.records.last().map(format_diff)
    }

    /// Pop and undo the top record on disk, optionally notifying [`crate::harness::shadow::ShadowStore`].
    /// If the disk operation fails, the record stays on the stack so the user can retry.
    pub fn undo_latest(
        &mut self,
        shadow: Option<&mut crate::harness::shadow::ShadowStore>,
    ) -> Result<Option<String>, String> {
        let Some(rec) = self.records.last().cloned() else {
            return Ok(None);
        };
        let msg = match shadow {
            Some(store) => undo_and_notify_shadow(&rec, store)?,
            None => undo_record(&rec)?,
        };
        self.records.pop();
        Ok(Some(msg))
    }
}

/// Read the current on-disk contents of `path`, or `None` if it does not exist / is unreadable.
pub fn read_previous_contents(path: &Path) -> Option<String> {
    std::fs::read_to_string(path).ok()
}

/// Atomically write `content` to `path` (temp file in same directory + rename).
pub fn atomic_write_text(path: &Path, content: &str) -> Result<(), String> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    if !parent.as_os_str().is_empty() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
    }
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("file");
    let seq = UNDO_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".{fname}.undo.tmp.{}.{seq}", std::process::id()));
    std::fs::write(&tmp, content).map_err(|e| format!("write tmp {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("rename {} -> {}: {e}", tmp.display(), path.display())
    })
}

/// Render a readable unified/line-numbered diff for `rec`: `-` removed lines / `+` added lines
/// with 1-based line numbers and a 2-line context window. Newly created files (`previous == None`)
/// show all lines as added.
pub fn format_diff(rec: &EditRecord) -> String {
    let mut out = format!("DIFF · {} · {}\n", rec.relative_path, rec.tool);
    const MAX_LINES: usize = 200;
    match &rec.previous {
        None => {
            out.push_str("--- /dev/null\n");
            out.push_str(&format!("+++ b/{}\n", rec.relative_path));
            if rec.new.is_empty() {
                out.push_str("(new empty file)\n");
                return out;
            }
            out.push_str("(new file — all lines added)\n");
            for (i, line) in rec.new.lines().enumerate() {
                if i >= MAX_LINES {
                    out.push_str("... (diff truncated)\n");
                    break;
                }
                out.push_str(&format!("+ {:>5} | {line}\n", i + 1));
            }
        }
        Some(prev) => {
            out.push_str(&format!("--- a/{}\n", rec.relative_path));
            out.push_str(&format!("+++ b/{}\n", rec.relative_path));
            let p: Vec<&str> = prev.lines().collect();
            let n: Vec<&str> = rec.new.lines().collect();
            if p == n && prev == &rec.new {
                out.push_str("(no changes)\n");
                return out;
            }
            let mut pre = 0usize;
            while pre < p.len() && pre < n.len() && p[pre] == n[pre] {
                pre += 1;
            }
            let mut suf = 0usize;
            while suf < p.len() - pre
                && suf < n.len() - pre
                && p[p.len() - 1 - suf] == n[n.len() - 1 - suf]
            {
                suf += 1;
            }
            let old_span_start = pre + 1;
            let old_span_len = p.len().saturating_sub(pre + suf);
            let new_span_start = pre + 1;
            let new_span_len = n.len().saturating_sub(pre + suf);
            out.push_str(&format!(
                "@@ -{},{} +{},{} @@\n",
                old_span_start, old_span_len, new_span_start, new_span_len
            ));

            let mut emitted = 0usize;
            let mut truncated = false;
            let mut emit = |marker: &str, num: usize, line: &str| {
                if emitted >= MAX_LINES {
                    truncated = true;
                    return;
                }
                out.push_str(&format!("{marker} {:>5} | {line}\n", num));
                emitted += 1;
            };
            for (idx, line) in p.iter().enumerate().take(pre).skip(pre.saturating_sub(2)) {
                emit(" ", idx + 1, line);
            }
            for (idx, line) in p.iter().enumerate().take(p.len() - suf).skip(pre) {
                emit("-", idx + 1, line);
            }
            for (idx, line) in n.iter().enumerate().take(n.len() - suf).skip(pre) {
                emit("+", idx + 1, line);
            }
            let after_start = n.len() - suf;
            let after_end = (after_start + 2).min(n.len());
            for (idx, line) in n.iter().enumerate().take(after_end).skip(after_start) {
                emit(" ", idx + 1, line);
            }
            if truncated {
                out.push_str("... (diff truncated)\n");
            }
        }
    }
    out
}

/// Undo one recorded edit: restore previous contents atomically (or delete the newly created
/// file if `previous` is `None`). Returns a human-readable description of what was undone.
pub fn undo_record(rec: &EditRecord) -> Result<String, String> {
    match &rec.previous {
        Some(prev) => {
            atomic_write_text(&rec.canonical_path, prev)?;
            Ok(format!(
                "restored {} ({} bytes) from {}",
                rec.relative_path,
                prev.len(),
                rec.tool
            ))
        }
        None => {
            if rec.canonical_path.exists() {
                std::fs::remove_file(&rec.canonical_path)
                    .map_err(|e| format!("remove {}: {e}", rec.canonical_path.display()))?;
            }
            Ok(format!(
                "removed newly created {} (from {})",
                rec.relative_path, rec.tool
            ))
        }
    }
}

/// Undo `rec` on disk and synchronize `ShadowStore`: marks restored files stale & prioritized,
/// or marks removed newly created files deleted.
pub fn undo_and_notify_shadow(
    rec: &EditRecord,
    store: &mut crate::harness::shadow::ShadowStore,
) -> Result<String, String> {
    let msg = undo_record(rec)?;
    if let Ok(rel) = rec.canonical_path.strip_prefix(store.workdir()) {
        let rel = rel.to_string_lossy().replace('\\', "/");
        if rec.previous.is_some() {
            let _ = store.mark_modified_and_prioritize(&rel);
        } else {
            let _ = store.mark_deleted(&rel);
        }
    }
    Ok(msg)
}
