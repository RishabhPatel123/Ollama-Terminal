use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::config::MAX_STREAM_EXCERPT_BYTES;

/// Default line limit for `read_file`.
pub const DEFAULT_READ_MAX_LINES: usize = 200;
/// Hard ceiling on `max_lines` for `read_file` (SPEC §6.1).
pub const MAX_READ_LINES: usize = 500;
/// Hard byte cap on `read_file` output so single giant lines cannot blow up `num_ctx`.
pub const MAX_READ_OUTPUT_BYTES: usize = 32 * 1024;
/// Prefix probe size for binary detection.
const BINARY_PROBE_BYTES: usize = 8 * 1024;

/// Default entry limit for `list_dir`.
pub const DEFAULT_LIST_MAX_ENTRIES: usize = 100;
/// Hard ceiling on `max_entries` for `list_dir` (SPEC §6.1).
pub const MAX_LIST_ENTRIES: usize = 300;

/// Maximum preview lines shown in a `write_file` diff preview.
const MAX_DIFF_PREVIEW_LINES: usize = 80;

/// Arguments for the `read_file` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadFileArgs {
    pub path: String,
    #[serde(default)]
    pub start_line: Option<usize>,
    #[serde(default)]
    pub max_lines: Option<usize>,
}

/// Arguments for the `write_file` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WriteFileArgs {
    pub path: String,
    pub content: String,
    #[serde(default)]
    pub mode: Option<String>,
}

/// Normalized write mode for `write_file`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WriteMode {
    Overwrite,
    Append,
}

impl WriteMode {
    pub fn parse(raw: Option<&str>) -> anyhow::Result<Self> {
        match raw.map(str::trim) {
            None | Some("") | Some("overwrite") => Ok(Self::Overwrite),
            Some("append") => Ok(Self::Append),
            Some(other) => bail!("invalid write_file mode '{other}' (expected 'overwrite' or 'append')"),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Overwrite => "overwrite",
            Self::Append => "append",
        }
    }
}

/// Arguments for the `list_dir` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ListDirArgs {
    pub path: String,
    #[serde(default)]
    pub max_entries: Option<usize>,
    #[serde(default)]
    pub include_hidden: Option<bool>,
}

/// Arguments for the surgical `edit_file` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EditFileArgs {
    pub path: String,
    pub old_text: String,
    pub new_text: String,
    #[serde(default)]
    pub replace_all: Option<bool>,
}

/// Arguments for the recursive workspace `search_files` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchFilesArgs {
    pub query: String,
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub regex: Option<bool>,
    #[serde(default)]
    pub max_results: Option<usize>,
}

const DEFAULT_SEARCH_MAX_RESULTS: usize = 50;
const MAX_SEARCH_RESULTS: usize = 200;
const MAX_SEARCH_FILES_SCANNED: usize = 2_000;
const MAX_SEARCH_FILE_BYTES: u64 = 2 * 1024 * 1024;

/// Concise diff preview generated for `Review` / `Auto` escalation UI cards.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WriteDiffPreview {
    pub target_path: PathBuf,
    pub mode: WriteMode,
    pub file_existed: bool,
    pub preview: String,
}

/// Resolve a potentially relative path against `cwd`.
pub fn resolve_tool_path(raw_path: &str, cwd: &Path) -> anyhow::Result<PathBuf> {
    let trimmed = raw_path.trim();
    if trimmed.is_empty() {
        bail!("path cannot be empty");
    }
    let p = Path::new(trimmed);
    if p.is_absolute() {
        Ok(p.to_path_buf())
    } else if cwd.as_os_str().is_empty() {
        Ok(p.to_path_buf())
    } else {
        Ok(cwd.join(p))
    }
}

/// Execute `read_file` with bounded `start_line` (1-indexed), `max_lines <= 500`, and binary detection.
pub fn execute_read_file(args: &ReadFileArgs, cwd: &Path) -> anyhow::Result<String> {
    let path = resolve_tool_path(&args.path, cwd)?;
    let meta = std::fs::metadata(&path)
        .with_context(|| format!("failed to stat '{}'", path.display()))?;
    if !meta.is_file() {
        bail!("path is not a regular file: '{}'", path.display());
    }
    let file_size = meta.len();

    let mut probe_file = std::fs::File::open(&path)
        .with_context(|| format!("failed to open '{}'", path.display()))?;
    let mut probe = vec![0u8; BINARY_PROBE_BYTES.min(file_size as usize)];
    let probe_len = probe_file.read(&mut probe)?;
    probe.truncate(probe_len);

    if let Some(reason) = detect_binary_summary(&probe) {
        return Ok(format!(
            "Binary file detected (refusing raw dump): {}\nSize: {} bytes\nSummary: {}",
            path.display(),
            file_size,
            reason
        ));
    }

    let start_line = args.start_line.unwrap_or(1).max(1);
    let max_lines = args
        .max_lines
        .unwrap_or(DEFAULT_READ_MAX_LINES)
        .clamp(1, MAX_READ_LINES);

    let file = std::fs::File::open(&path)
        .with_context(|| format!("failed to reopen '{}'", path.display()))?;
    let mut reader = BufReader::new(file);

    let mut line_no = 0usize;
    let mut collected: Vec<String> = Vec::new();
    let mut output_bytes = 0usize;
    let mut hit_byte_cap = false;
    let mut has_more_lines = false;
    let mut total_lines_seen = 0usize;
    let mut buf = Vec::new();

    loop {
        buf.clear();
        let read_bytes = reader
            .read_until(b'\n', &mut buf)
            .with_context(|| format!("failed reading '{}'", path.display()))?;
        if read_bytes == 0 {
            break;
        }
        line_no += 1;
        total_lines_seen = line_no;

        if buf.contains(&0u8) {
            return Ok(format!(
                "Binary file detected at line {} (NUL byte encountered): {}\nSize: {} bytes",
                line_no,
                path.display(),
                file_size
            ));
        }

        if line_no < start_line {
            continue;
        }

        if collected.len() >= max_lines {
            has_more_lines = true;
            break;
        }

        let text = match std::str::from_utf8(&buf) {
            Ok(s) => s,
            Err(_) => {
                return Ok(format!(
                    "Non-UTF-8 / binary content detected at line {}: {}\nSize: {} bytes",
                    line_no,
                    path.display(),
                    file_size
                ));
            }
        };

        let trimmed_line = text.trim_end_matches(&['\r', '\n'][..]);
        let formatted = format!("{line_no:>5} | {trimmed_line}");

        if output_bytes + formatted.len() + 1 > MAX_READ_OUTPUT_BYTES && !collected.is_empty() {
            hit_byte_cap = true;
            has_more_lines = true;
            break;
        }

        let line_slice = if formatted.len() > MAX_READ_OUTPUT_BYTES {
            let end = floor_char_boundary(&formatted, MAX_READ_OUTPUT_BYTES);
            hit_byte_cap = true;
            format!("{}...[line truncated]", &formatted[..end])
        } else {
            formatted
        };

        output_bytes += line_slice.len() + 1;
        collected.push(line_slice);
    }

    if collected.is_empty() {
        return Ok(format!(
            "File: {} ({} bytes, {} lines)\n(no lines at or after start_line={})",
            path.display(),
            file_size,
            total_lines_seen,
            start_line
        ));
    }

    let end_line = start_line + collected.len() - 1;
    let mut header = format!(
        "File: {} ({} bytes) | lines {}-{}",
        path.display(),
        file_size,
        start_line,
        end_line
    );
    if has_more_lines {
        header.push_str(" | more lines available");
    } else {
        header.push_str(" | EOF");
    }
    if hit_byte_cap {
        header.push_str(" [output capped at 32 KiB]");
    }

    Ok(format!("{header}\n{}", collected.join("\n")))
}

/// Generate a concise diff preview before executing `write_file` (used for `Review` UI).
pub fn preview_write_diff(args: &WriteFileArgs, cwd: &Path) -> anyhow::Result<WriteDiffPreview> {
    let target_path = resolve_tool_path(&args.path, cwd)?;
    let mode = WriteMode::parse(args.mode.as_deref())?;

    let (file_existed, existing_text) = match std::fs::read(&target_path) {
        Ok(bytes) => {
            if detect_binary_summary(&bytes[..bytes.len().min(BINARY_PROBE_BYTES)]).is_some() {
                (true, None)
            } else {
                (true, String::from_utf8(bytes).ok())
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (false, Some(String::new())),
        Err(e) => {
            return Err(e).with_context(|| {
                format!("failed to read existing file '{}' for diff preview", target_path.display())
            });
        }
    };

    let preview = match existing_text {
        None => format!(
            "--- {}\n+++ {}\n[existing file is binary; {} ({} bytes)]",
            target_path.display(),
            target_path.display(),
            mode.as_str(),
            args.content.len()
        ),
        Some(old) => {
            let new_full = match mode {
                WriteMode::Overwrite => args.content.clone(),
                WriteMode::Append => format!("{old}{}", args.content),
            };
            format_concise_line_diff(&target_path, &old, &new_full, mode)
        }
    };

    Ok(WriteDiffPreview {
        target_path,
        mode,
        file_existed,
        preview,
    })
}

/// Write bytes atomically via temp file in `target_path`'s parent directory + `sync_all()` + rename.
fn write_atomic_bytes(target_path: &Path, bytes: &[u8]) -> anyhow::Result<usize> {
    let parent = target_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)
        .with_context(|| format!("failed to create parent directory '{}'", parent.display()))?;

    let tmp_name = format!(
        ".tmp-{}-{}",
        target_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("write"),
        Uuid::new_v4()
    );
    let tmp_path = parent.join(tmp_name);

    let result = (|| -> anyhow::Result<usize> {
        let mut tmp_file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .with_context(|| format!("failed to create temp file '{}'", tmp_path.display()))?;

        tmp_file.write_all(bytes)?;
        tmp_file.sync_all()?;
        drop(tmp_file);

        std::fs::rename(&tmp_path, target_path).with_context(|| {
            format!(
                "failed to atomically replace '{}' from '{}'",
                target_path.display(),
                tmp_path.display()
            )
        })?;

        Ok(bytes.len())
    })();

    if result.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }

    result
}

/// Execute `write_file` atomically via temp file in the target's parent directory + `sync_all()` + rename.
pub fn execute_write_file(args: &WriteFileArgs, cwd: &Path) -> anyhow::Result<String> {
    let target_path = resolve_tool_path(&args.path, cwd)?;
    let mode = WriteMode::parse(args.mode.as_deref())?;

    let total_bytes = if mode == WriteMode::Append && target_path.exists() {
        let mut payload = std::fs::read(&target_path).with_context(|| {
            format!(
                "failed to open existing file '{}' for atomic append",
                target_path.display()
            )
        })?;
        payload.extend_from_slice(args.content.as_bytes());
        write_atomic_bytes(&target_path, &payload)?
    } else {
        write_atomic_bytes(&target_path, args.content.as_bytes())?
    };

    Ok(format!(
        "Wrote '{}' (mode={}, appended_or_written={} bytes, total_file_bytes={})",
        target_path.display(),
        mode.as_str(),
        args.content.len(),
        total_bytes
    ))
}

fn prepare_edit_replacement(
    args: &EditFileArgs,
    cwd: &Path,
) -> anyhow::Result<(PathBuf, String, String, usize)> {
    if args.old_text.is_empty() {
        bail!("old_text cannot be empty");
    }
    let target_path = resolve_tool_path(&args.path, cwd)?;
    let raw = std::fs::read(&target_path)
        .with_context(|| format!("failed to read '{}' for edit_file", target_path.display()))?;
    if let Some(reason) = detect_binary_summary(&raw[..raw.len().min(BINARY_PROBE_BYTES)]) {
        bail!("refusing to edit binary file '{}': {reason}", target_path.display());
    }
    let old = String::from_utf8(raw)
        .with_context(|| format!("file '{}' is not valid UTF-8", target_path.display()))?;

    let match_count = old.match_indices(&args.old_text).count();
    if match_count == 0 {
        bail!(
            "old_text was not found in '{}'; use read_file to inspect exact text before editing",
            target_path.display()
        );
    }
    let replace_all = args.replace_all.unwrap_or(false);
    if match_count > 1 && !replace_all {
        bail!(
            "old_text matched {match_count} times in '{}'; include more surrounding context or set replace_all=true",
            target_path.display()
        );
    }

    let (new, replaced_count) = if replace_all {
        (old.replace(&args.old_text, &args.new_text), match_count)
    } else {
        (old.replacen(&args.old_text, &args.new_text, 1), 1)
    };

    Ok((target_path, old, new, replaced_count))
}

/// Generate a concise diff preview for `edit_file` (used for `Review` / `Auto` approval UI).
pub fn preview_edit_diff(args: &EditFileArgs, cwd: &Path) -> anyhow::Result<WriteDiffPreview> {
    let (target_path, old, new, _) = prepare_edit_replacement(args, cwd)?;
    let preview = format_concise_line_diff(&target_path, &old, &new, WriteMode::Overwrite);
    Ok(WriteDiffPreview {
        target_path,
        mode: WriteMode::Overwrite,
        file_existed: true,
        preview,
    })
}

/// Execute surgical `edit_file` atomically with exact match validation.
pub fn execute_edit_file(args: &EditFileArgs, cwd: &Path) -> anyhow::Result<String> {
    let (target_path, old, new, count) = prepare_edit_replacement(args, cwd)?;
    let total_bytes = write_atomic_bytes(&target_path, new.as_bytes())?;
    let diff = format_concise_line_diff(&target_path, &old, &new, WriteMode::Overwrite);
    Ok(format!(
        "Edited '{}' ({count} replacement(s), total_file_bytes={total_bytes})\n{diff}",
        target_path.display()
    ))
}

/// Execute bounded recursive text/regex search across UTF-8 workspace files.
pub fn execute_search_files(args: &SearchFilesArgs, cwd: &Path) -> anyhow::Result<String> {
    let query = args.query.trim();
    if query.is_empty() {
        bail!("search query cannot be empty");
    }
    let root = resolve_tool_path(args.path.as_deref().unwrap_or("."), cwd)?;
    if !root.exists() {
        bail!("search path does not exist: '{}'", root.display());
    }

    let max_results = args
        .max_results
        .unwrap_or(DEFAULT_SEARCH_MAX_RESULTS)
        .clamp(1, MAX_SEARCH_RESULTS);
    let use_regex = args.regex.unwrap_or(false);
    let compiled_re = if use_regex {
        Some(
            regex::RegexBuilder::new(query)
                .case_insensitive(true)
                .build()
                .with_context(|| format!("invalid search regex '{query}'"))?,
        )
    } else {
        None
    };
    let query_lower = query.to_ascii_lowercase();

    let mut files_scanned = 0usize;
    let mut matches: Vec<String> = Vec::new();
    let mut total_bytes = 0usize;
    let mut hit_cap = false;
    let mut stack: Vec<PathBuf> = vec![root.clone()];

    while let Some(cur) = stack.pop() {
        if matches.len() >= max_results || files_scanned >= MAX_SEARCH_FILES_SCANNED || hit_cap {
            break;
        }
        let Ok(meta) = std::fs::metadata(&cur) else {
            continue;
        };
        if meta.is_dir() {
            let Ok(rd) = std::fs::read_dir(&cur) else {
                continue;
            };
            let mut children: Vec<PathBuf> = rd
                .filter_map(Result::ok)
                .filter(|entry| {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    if name == ".git" || name == "target" || name == "node_modules" {
                        return false;
                    }
                    !is_hidden_entry(&name, entry)
                })
                .map(|e| e.path())
                .collect();
            children.sort();
            for child in children.into_iter().rev() {
                stack.push(child);
            }
            continue;
        }

        if meta.len() > MAX_SEARCH_FILE_BYTES {
            continue;
        }
        files_scanned += 1;
        let Ok(bytes) = std::fs::read(&cur) else {
            continue;
        };
        if detect_binary_summary(&bytes[..bytes.len().min(BINARY_PROBE_BYTES)]).is_some() {
            continue;
        }
        let Ok(text) = std::str::from_utf8(&bytes) else {
            continue;
        };

        let display_rel = cur
            .strip_prefix(&root)
            .ok()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(&cur);

        for (idx, line) in text.lines().enumerate() {
            let matched = match &compiled_re {
                Some(re) => re.is_match(line),
                None => line.to_ascii_lowercase().contains(&query_lower),
            };
            if matched {
                let trimmed = line.trim_end_matches('\r');
                let preview: String = trimmed.chars().take(200).collect();
                let entry_line = if trimmed.chars().count() > 200 {
                    format!("{}:{}: {}...", display_rel.display(), idx + 1, preview)
                } else {
                    format!("{}:{}: {}", display_rel.display(), idx + 1, preview)
                };
                if total_bytes + entry_line.len() + 1 > MAX_READ_OUTPUT_BYTES {
                    hit_cap = true;
                    break;
                }
                total_bytes += entry_line.len() + 1;
                matches.push(entry_line);
                if matches.len() >= max_results {
                    break;
                }
            }
        }
    }

    if matches.is_empty() {
        return Ok(format!(
            "No matches for '{}' in '{}' (scanned {} file(s)).",
            query,
            root.display(),
            files_scanned
        ));
    }

    let truncated_note = if matches.len() >= max_results || hit_cap || files_scanned >= MAX_SEARCH_FILES_SCANNED {
        " (truncated at limit)"
    } else {
        ""
    };
    Ok(format!(
        "Search '{}' in '{}' -> {} match(es) across {} file(s){truncated_note}:\n{}",
        query,
        root.display(),
        matches.len(),
        files_scanned,
        matches.join("\n")
    ))
}

/// Execute non-recursive `list_dir` bounded to `max_entries <= 300`.
pub fn execute_list_dir(args: &ListDirArgs, cwd: &Path) -> anyhow::Result<String> {
    let dir_path = resolve_tool_path(&args.path, cwd)?;
    let meta = std::fs::metadata(&dir_path)
        .with_context(|| format!("failed to stat '{}'", dir_path.display()))?;
    if !meta.is_dir() {
        bail!("path is not a directory: '{}'", dir_path.display());
    }

    let max_entries = args
        .max_entries
        .unwrap_or(DEFAULT_LIST_MAX_ENTRIES)
        .clamp(1, MAX_LIST_ENTRIES);
    let include_hidden = args.include_hidden.unwrap_or(false);

    let mut entries: Vec<(bool, String, Option<u64>)> = Vec::new();
    let rd = std::fs::read_dir(&dir_path)
        .with_context(|| format!("failed to read directory '{}'", dir_path.display()))?;

    for item in rd {
        let item = match item {
            Ok(e) => e,
            Err(_) => continue,
        };
        let name = item.file_name().to_string_lossy().into_owned();
        if !include_hidden && is_hidden_entry(&name, &item) {
            continue;
        }
        let file_type = item.file_type().ok();
        let is_dir = file_type.as_ref().is_some_and(|ft| ft.is_dir());
        let is_symlink = file_type.as_ref().is_some_and(|ft| ft.is_symlink());
        let size = if !is_dir {
            item.metadata().ok().map(|m| m.len())
        } else {
            None
        };
        let label = if is_symlink && is_dir {
            format!("{name}/ -> [symlink]")
        } else if is_symlink {
            format!("{name} -> [symlink]")
        } else if is_dir {
            format!("{name}/")
        } else {
            name
        };
        entries.push((is_dir, label, size));
    }

    entries.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.to_ascii_lowercase().cmp(&b.1.to_ascii_lowercase()))
            .then_with(|| a.1.cmp(&b.1))
    });

    let total_visible = entries.len();
    let truncated = total_visible > max_entries;
    entries.truncate(max_entries);

    let mut lines = Vec::with_capacity(entries.len() + 2);
    if truncated {
        lines.push(format!(
            "Directory: {} (showing {} of {} entries; max_entries={})",
            dir_path.display(),
            entries.len(),
            total_visible,
            max_entries
        ));
    } else {
        lines.push(format!(
            "Directory: {} ({} entries)",
            dir_path.display(),
            entries.len()
        ));
    }

    if entries.is_empty() {
        lines.push("(empty)".to_string());
    } else {
        for (is_dir, label, size) in entries {
            if is_dir {
                lines.push(format!("  [dir]  {label}"));
            } else if let Some(sz) = size {
                lines.push(format!("  [file] {label} ({sz} B)"));
            } else {
                lines.push(format!("  [file] {label}"));
            }
        }
    }

    Ok(lines.join("\n"))
}

fn is_hidden_entry(name: &str, entry: &std::fs::DirEntry) -> bool {
    if name.starts_with('.') {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_HIDDEN: u32 = 0x2;
        if let Ok(meta) = entry.metadata() {
            if meta.file_attributes() & FILE_ATTRIBUTE_HIDDEN != 0 {
                return true;
            }
        }
    }
    #[cfg(not(windows))]
    let _ = entry;
    false
}

/// Detect binary files by magic signature, NUL bytes, or invalid UTF-8 / control-byte density.
pub fn detect_binary_summary(prefix: &[u8]) -> Option<String> {
    if prefix.is_empty() {
        return None;
    }

    // Known binary magic signatures.
    if prefix.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Some("PNG image (magic header)".to_string());
    }
    if prefix.starts_with(b"\xff\xd8\xff") {
        return Some("JPEG image (magic header)".to_string());
    }
    if prefix.starts_with(b"GIF87a") || prefix.starts_with(b"GIF89a") {
        return Some("GIF image (magic header)".to_string());
    }
    if prefix.len() >= 12 && &prefix[0..4] == b"RIFF" && &prefix[8..12] == b"WEBP" {
        return Some("WebP image (magic header)".to_string());
    }
    if prefix.starts_with(b"%PDF-") {
        return Some("PDF document (magic header)".to_string());
    }
    if prefix.starts_with(b"\x7fELF") {
        return Some("ELF binary executable/object (magic header)".to_string());
    }
    if prefix.starts_with(b"MZ") && prefix.contains(&0u8) {
        return Some("PE/MZ executable or DLL (magic header)".to_string());
    }
    if prefix.starts_with(b"PK\x03\x04") || prefix.starts_with(b"PK\x05\x06") {
        return Some("ZIP archive (magic header)".to_string());
    }
    if prefix.starts_with(b"SQLite format 3\0") {
        return Some("SQLite 3 database (magic header)".to_string());
    }
    if prefix.starts_with(b"\x00asm") {
        return Some("WebAssembly binary (magic header)".to_string());
    }

    if let Some(pos) = prefix.iter().position(|&b| b == 0) {
        return Some(format!("contains NUL byte at offset {pos}"));
    }

    // Validate UTF-8 allowing a possibly split multi-byte sequence right at the probe boundary.
    match std::str::from_utf8(prefix) {
        Ok(text) => {
            let control_count = text
                .chars()
                .filter(|&c| c.is_control() && c != '\n' && c != '\r' && c != '\t')
                .count();
            let total_chars = text.chars().count().max(1);
            if control_count > 4 && control_count * 10 > total_chars {
                return Some(format!(
                    "high density of control bytes ({control_count}/{total_chars} chars)"
                ));
            }
            None
        }
        Err(err) => {
            // If error is purely due to truncated UTF-8 at end of the probe buffer, ignore it.
            if err.error_len().is_none() && prefix.len() >= BINARY_PROBE_BYTES {
                None
            } else {
                Some(format!(
                    "invalid UTF-8 byte sequence at offset {}",
                    err.valid_up_to()
                ))
            }
        }
    }
}

fn format_concise_line_diff(path: &Path, old: &str, new: &str, mode: WriteMode) -> String {
    let old_lines: Vec<&str> = old.lines().collect();
    let new_lines: Vec<&str> = new.lines().collect();

    let mut prefix = 0usize;
    while prefix < old_lines.len()
        && prefix < new_lines.len()
        && old_lines[prefix] == new_lines[prefix]
    {
        prefix += 1;
    }

    let mut old_suffix = old_lines.len();
    let mut new_suffix = new_lines.len();
    while old_suffix > prefix
        && new_suffix > prefix
        && old_lines[old_suffix - 1] == new_lines[new_suffix - 1]
    {
        old_suffix -= 1;
        new_suffix -= 1;
    }

    let mut out = Vec::new();
    out.push(format!("--- a/{} ({})", path.display(), mode.as_str()));
    out.push(format!("+++ b/{}", path.display()));

    if prefix == old_lines.len() && prefix == new_lines.len() && old == new {
        out.push("(no content changes)".to_string());
        return out.join("\n");
    }

    let ctx_start = prefix.saturating_sub(2);
    let ctx_end_old = (old_suffix + 2).min(old_lines.len());
    let ctx_end_new = (new_suffix + 2).min(new_lines.len());
    out.push(format!(
        "@@ -{},{} +{},{} @@",
        ctx_start + 1,
        ctx_end_old.saturating_sub(ctx_start),
        ctx_start + 1,
        ctx_end_new.saturating_sub(ctx_start)
    ));

    let mut emitted = 0usize;
    for line in &old_lines[ctx_start..prefix] {
        if emitted >= MAX_DIFF_PREVIEW_LINES {
            break;
        }
        out.push(format!(" {line}"));
        emitted += 1;
    }
    for line in &old_lines[prefix..old_suffix] {
        if emitted >= MAX_DIFF_PREVIEW_LINES {
            out.push("...[diff truncated]".to_string());
            break;
        }
        out.push(format!("-{line}"));
        emitted += 1;
    }
    if emitted < MAX_DIFF_PREVIEW_LINES {
        for line in &new_lines[prefix..new_suffix] {
            if emitted >= MAX_DIFF_PREVIEW_LINES {
                out.push("...[diff truncated]".to_string());
                break;
            }
            out.push(format!("+{line}"));
            emitted += 1;
        }
    }
    if emitted < MAX_DIFF_PREVIEW_LINES {
        for line in &new_lines[new_suffix..ctx_end_new] {
            if emitted >= MAX_DIFF_PREVIEW_LINES {
                break;
            }
            out.push(format!(" {line}"));
            emitted += 1;
        }
    }

    let joined = out.join("\n");
    if joined.len() > MAX_STREAM_EXCERPT_BYTES {
        let end = floor_char_boundary(&joined, MAX_STREAM_EXCERPT_BYTES);
        format!("{}\n...[diff truncated]", &joined[..end])
    } else {
        joined
    }
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_file_bounds_lines_and_detects_binary() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let text_path = tmp.path().join("sample.txt");
        let content: String = (1..=600).map(|i| format!("line {i}\n")).collect();
        std::fs::write(&text_path, content).expect("write sample");

        let out = execute_read_file(
            &ReadFileArgs {
                path: "sample.txt".into(),
                start_line: Some(10),
                max_lines: Some(999), // Clamped to 500
            },
            tmp.path(),
        )
        .expect("read_file");
        assert!(out.contains("lines 10-509"));
        assert!(out.contains("   10 | line 10"));
        assert!(out.contains("  509 | line 509"));
        assert!(!out.contains("  510 | line 510"));

        let bin_path = tmp.path().join("img.png");
        std::fs::write(&bin_path, b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR").expect("write png");
        let bin_out = execute_read_file(
            &ReadFileArgs {
                path: "img.png".into(),
                start_line: None,
                max_lines: None,
            },
            tmp.path(),
        )
        .expect("read binary");
        assert!(bin_out.contains("Binary file detected"));
        assert!(bin_out.contains("PNG image"));
    }

    #[test]
    fn write_file_atomic_overwrite_append_and_diff_preview() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let args = WriteFileArgs {
            path: "nested/dir/hello.txt".into(),
            content: "alpha\nbeta\n".into(),
            mode: Some("overwrite".into()),
        };
        let preview1 = preview_write_diff(&args, tmp.path()).expect("preview1");
        assert!(!preview1.file_existed);
        assert!(preview1.preview.contains("+alpha"));

        execute_write_file(&args, tmp.path()).expect("write overwrite");
        let file_path = tmp.path().join("nested/dir/hello.txt");
        assert_eq!(std::fs::read_to_string(&file_path).unwrap(), "alpha\nbeta\n");

        let append_args = WriteFileArgs {
            path: "nested/dir/hello.txt".into(),
            content: "gamma\n".into(),
            mode: Some("append".into()),
        };
        let preview2 = preview_write_diff(&append_args, tmp.path()).expect("preview2");
        assert!(preview2.file_existed);
        assert!(preview2.preview.contains("+gamma"));

        execute_write_file(&append_args, tmp.path()).expect("write append");
        assert_eq!(
            std::fs::read_to_string(&file_path).unwrap(),
            "alpha\nbeta\ngamma\n"
        );
    }

    #[test]
    fn list_dir_respects_hidden_and_max_entries_cap() {
        let tmp = tempfile::tempdir().expect("tempdir");
        std::fs::write(tmp.path().join(".hidden"), b"secret").unwrap();
        std::fs::create_dir(tmp.path().join("sub")).unwrap();
        for i in 0..10 {
            std::fs::write(tmp.path().join(format!("f{i}.txt")), b"hi").unwrap();
        }

        let no_hidden = execute_list_dir(
            &ListDirArgs {
                path: ".".into(),
                max_entries: Some(5),
                include_hidden: Some(false),
            },
            tmp.path(),
        )
        .expect("list_dir");
        assert!(!no_hidden.contains(".hidden"));
        assert!(no_hidden.contains("showing 5 of 11 entries"));

        let with_hidden = execute_list_dir(
            &ListDirArgs {
                path: ".".into(),
                max_entries: Some(500),
                include_hidden: Some(true),
            },
            tmp.path(),
        )
        .expect("list_dir hidden");
        assert!(with_hidden.contains(".hidden"));
        assert!(with_hidden.contains("12 entries"));
    }

    #[test]
    fn edit_file_performs_surgical_replacement_and_rejects_ambiguous_or_missing() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let file = tmp.path().join("cfg.txt");
        std::fs::write(&file, "port=8080\nhost=localhost\nport=8080\n").unwrap();

        let err_missing = execute_edit_file(
            &EditFileArgs {
                path: "cfg.txt".into(),
                old_text: "missing_key".into(),
                new_text: "x".into(),
                replace_all: None,
            },
            tmp.path(),
        )
        .unwrap_err();
        assert!(err_missing.to_string().contains("was not found"));

        let err_ambig = execute_edit_file(
            &EditFileArgs {
                path: "cfg.txt".into(),
                old_text: "port=8080".into(),
                new_text: "port=9090".into(),
                replace_all: Some(false),
            },
            tmp.path(),
        )
        .unwrap_err();
        assert!(err_ambig.to_string().contains("matched 2 times"));

        let preview = preview_edit_diff(
            &EditFileArgs {
                path: "cfg.txt".into(),
                old_text: "host=localhost".into(),
                new_text: "host=127.0.0.1".into(),
                replace_all: None,
            },
            tmp.path(),
        )
        .expect("diff preview");
        assert!(preview.preview.contains("-host=localhost"));
        assert!(preview.preview.contains("+host=127.0.0.1"));

        let ok = execute_edit_file(
            &EditFileArgs {
                path: "cfg.txt".into(),
                old_text: "port=8080".into(),
                new_text: "port=9090".into(),
                replace_all: Some(true),
            },
            tmp.path(),
        )
        .expect("edit_file replace_all");
        assert!(ok.contains("2 replacement(s)"));
        assert_eq!(
            std::fs::read_to_string(&file).unwrap(),
            "port=9090\nhost=localhost\nport=9090\n"
        );
    }

    #[test]
    fn search_files_matches_literal_and_regex_skipping_binaries() {
        let tmp = tempfile::tempdir().expect("tempdir");
        std::fs::create_dir_all(tmp.path().join("src")).unwrap();
        std::fs::write(
            tmp.path().join("src/app.rs"),
            "fn connect_ollama() {}\nlet token_limit = 4096;\n",
        )
        .unwrap();
        std::fs::write(tmp.path().join("src/blob.bin"), b"\x7fELF\x00connect_ollama").unwrap();

        let lit = execute_search_files(
            &SearchFilesArgs {
                query: "CONNECT_OLLAMA".into(),
                path: None,
                regex: Some(false),
                max_results: Some(10),
            },
            tmp.path(),
        )
        .expect("literal search");
        assert!(lit.contains("app.rs:1: fn connect_ollama() {}"));
        assert!(!lit.contains("blob.bin"));

        let re = execute_search_files(
            &SearchFilesArgs {
                query: r"limit\s*=\s*\d+".into(),
                path: Some("src".into()),
                regex: Some(true),
                max_results: Some(10),
            },
            tmp.path(),
        )
        .expect("regex search");
        assert!(re.contains("app.rs:2:"));
    }
}