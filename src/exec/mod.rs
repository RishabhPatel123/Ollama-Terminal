pub mod jobs;
pub mod process_tree;
pub mod pty;
pub mod runner;

use std::path::PathBuf;

use once_cell::sync::Lazy;
use regex::Regex;
use serde::{Deserialize, Serialize};

pub use jobs::{JobManager, JobSnapshot, JobStatus};
pub use pty::{InteractivePty, PtyConfig, PtyEventListener, PtyStatus};
pub use runner::CommandRunner;

/// Default maximum bytes kept per output stream (`stdout` / `stderr`): 12 KiB.
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 12 * 1024;

/// Default maximum lines kept per output stream (`stdout` / `stderr`).
pub const DEFAULT_MAX_OUTPUT_LINES: usize = 250;

/// Default command timeout in seconds.
pub const DEFAULT_TIMEOUT_SECS: u64 = 30;

/// Minimum allowed command timeout in seconds.
pub const MIN_TIMEOUT_SECS: u64 = 1;

/// Maximum allowed command timeout in seconds.
pub const MAX_TIMEOUT_SECS: u64 = 300;

/// Preferred shell for [`CommandRunner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ShellKind {
    /// OS default: `powershell.exe` on Windows, `/bin/bash` (fallback `/bin/sh`) on Unix.
    #[default]
    Auto,
    /// Windows PowerShell (`powershell.exe`).
    PowerShell,
    /// PowerShell Core (`pwsh.exe` on Windows, `pwsh` on Unix).
    Pwsh,
    /// POSIX/GNU Bash (`/bin/bash -c`).
    Bash,
    /// POSIX Bourne shell (`/bin/sh -c`).
    Sh,
}

/// Output bounding policy applied independently to `stdout` and `stderr`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TruncationPolicy {
    pub max_bytes: usize,
    pub max_lines: usize,
}

impl Default for TruncationPolicy {
    fn default() -> Self {
        Self {
            max_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            max_lines: DEFAULT_MAX_OUTPUT_LINES,
        }
    }
}

/// Request parameters for executing a non-interactive command via [`CommandRunner`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandRequest {
    pub command: String,
    pub cwd: PathBuf,
    pub timeout_secs: u64,
    pub shell: ShellKind,
    pub truncation: TruncationPolicy,
}

impl CommandRequest {
    pub fn new(command: impl Into<String>, cwd: impl Into<PathBuf>) -> Self {
        Self {
            command: command.into(),
            cwd: cwd.into(),
            timeout_secs: DEFAULT_TIMEOUT_SECS,
            shell: ShellKind::Auto,
            truncation: TruncationPolicy::default(),
        }
    }

    pub fn with_timeout_secs(mut self, timeout_secs: u64) -> Self {
        self.timeout_secs = timeout_secs.clamp(MIN_TIMEOUT_SECS, MAX_TIMEOUT_SECS);
        self
    }

    pub fn with_shell(mut self, shell: ShellKind) -> Self {
        self.shell = shell;
        self
    }

    pub fn with_truncation(mut self, truncation: TruncationPolicy) -> Self {
        self.truncation = truncation;
        self
    }
}

/// Structured output returned by [`CommandRunner`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandOutput {
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub cancelled: bool,
    pub duration_ms: u64,
    pub stdout: String,
    pub stderr: String,
    pub stdout_truncated_bytes: usize,
    pub stderr_truncated_bytes: usize,
}

static OSC_ESCAPE_RE: Lazy<Regex> = Lazy::new(|| {
    // OSC: ESC ] ... (BEL | ST)
    Regex::new(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)?").expect("valid OSC regex")
});

static DCS_LIKE_ESCAPE_RE: Lazy<Regex> = Lazy::new(|| {
    // DCS/SOS/PM/APC: ESC (P|X|^|_) ... (BEL | ST)
    Regex::new(r"\x1b[PX^_][^\x07\x1b]*(?:\x07|\x1b\\)?").expect("valid DCS/APC regex")
});

static CSI_ESCAPE_RE: Lazy<Regex> = Lazy::new(|| {
    // CSI: ESC [ or C1 0x9B followed by parameter/intermediate bytes and final byte
    Regex::new(r"(?:\x1b\[|\u{009b})[0-9;?]*[ -/]*[@-~]").expect("valid CSI regex")
});

static SHORT_ESCAPE_RE: Lazy<Regex> = Lazy::new(|| {
    // 2-byte/3-byte ESC sequences (charset designators, Fe/Fp/nF escapes)
    Regex::new(r"\x1b(?:[()#%*+\-./][A-Za-z0-9]|[@-Z\\\-_=>~<|{}])")
        .expect("valid short ESC regex")
});

/// Strip ANSI/VT escape sequences (CSI, OSC, DCS, short ESC) and normalize `\r\n` -> `\n`.
pub fn strip_ansi(input: &str) -> String {
    if input.is_empty() {
        return String::new();
    }

    let step1 = OSC_ESCAPE_RE.replace_all(input, "");
    let step2 = DCS_LIKE_ESCAPE_RE.replace_all(&step1, "");
    let step3 = CSI_ESCAPE_RE.replace_all(&step2, "");
    let step4 = SHORT_ESCAPE_RE.replace_all(&step3, "");

    // Strip any stray lone ESC bytes, normalize CRLF -> LF, and drop lone CR.
    let mut out = String::with_capacity(step4.len());
    let mut chars = step4.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\x1b' => {}
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    // Handled by following '\n'.
                }
            }
            other => out.push(other),
        }
    }
    out
}

/// Bound `input` to `policy.max_bytes` and `policy.max_lines`, keeping head + tail
/// with an explicit `[truncated X bytes]` marker when trimmed.
///
/// Returns `(bounded_text, truncated_content_bytes)`.
pub fn truncate_bounded(input: &str, policy: &TruncationPolicy) -> (String, usize) {
    if input.is_empty() {
        return (String::new(), 0);
    }

    let total_bytes = input.len();
    let total_lines = input.lines().count();

    if total_bytes <= policy.max_bytes && total_lines <= policy.max_lines {
        return (input.to_string(), 0);
    }

    if policy.max_bytes == 0 || policy.max_lines == 0 {
        return (String::new(), total_bytes);
    }

    // Reserve worst-case marker size (including surrounding newlines) so output stays <= max_bytes.
    let max_digits = total_bytes.to_string().len().max(1);
    let max_marker_bytes = "\n[truncated ".len() + max_digits + " bytes]\n".len();

    // Very small max_bytes budget: fall back to a compact head slice or marker.
    if policy.max_bytes <= max_marker_bytes + 16 {
        let end = floor_char_boundary(input, policy.max_bytes);
        let head = &input[..end];
        let truncated = total_bytes.saturating_sub(head.len());
        return (head.to_string(), truncated);
    }

    let content_byte_budget = policy.max_bytes - max_marker_bytes;
    let head_byte_budget = (content_byte_budget * 3) / 5;
    let tail_byte_budget = content_byte_budget - head_byte_budget;

    // Determine line budgets (reserve 1 line for `[truncated X bytes]`).
    let usable_lines = policy.max_lines.saturating_sub(1);
    if usable_lines == 0 {
        let marker = format!("[truncated {total_bytes} bytes]");
        if marker.len() <= policy.max_bytes {
            return (marker, total_bytes);
        }
        let end = floor_char_boundary(input, policy.max_bytes);
        return (input[..end].to_string(), total_bytes - end);
    }

    let head_line_budget = ((usable_lines * 3) / 5).max(1);
    let tail_line_budget = usable_lines - head_line_budget;

    // Compute head slice respecting both line and byte budgets.
    let head_end = compute_head_end(input, head_byte_budget, head_line_budget);
    // Compute tail slice from remaining bytes after `head_end`, respecting line and byte budgets.
    let tail_start = compute_tail_start(input, head_end, tail_byte_budget, tail_line_budget);

    let head = &input[..head_end];
    let tail = &input[tail_start..];
    let omitted_bytes = total_bytes.saturating_sub(head.len() + tail.len());

    if omitted_bytes == 0 {
        return (input.to_string(), 0);
    }

    let mut out = String::with_capacity(head.len() + tail.len() + max_marker_bytes);
    out.push_str(head);
    if !head.is_empty() && !head.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(&format!("[truncated {omitted_bytes} bytes]"));
    if !tail.is_empty() {
        if !tail.starts_with('\n') {
            out.push('\n');
        }
        out.push_str(tail);
    }

    // Final defensive clamp in case an extra newline pushed line count or byte count over limit.
    debug_assert!(out.len() <= policy.max_bytes);
    if out.lines().count() > policy.max_lines {
        // Trim one line from tail if needed to strictly obey max_lines.
        if let Some(pos) = tail.find('\n') {
            let trimmed_tail = &tail[pos + 1..];
            let new_omitted = total_bytes.saturating_sub(head.len() + trimmed_tail.len());
            let mut adjusted = String::with_capacity(head.len() + trimmed_tail.len() + max_marker_bytes);
            adjusted.push_str(head);
            if !head.is_empty() && !head.ends_with('\n') {
                adjusted.push('\n');
            }
            adjusted.push_str(&format!("[truncated {new_omitted} bytes]"));
            if !trimmed_tail.is_empty() {
                adjusted.push('\n');
                adjusted.push_str(trimmed_tail);
            }
            return (adjusted, new_omitted);
        }
    }

    (out, omitted_bytes)
}

fn compute_head_end(input: &str, max_bytes: usize, max_lines: usize) -> usize {
    if max_bytes == 0 || max_lines == 0 {
        return 0;
    }

    let mut lines_seen = 0usize;
    let mut line_limit_end = input.len();
    for (idx, b) in input.bytes().enumerate() {
        if b == b'\n' {
            lines_seen += 1;
            if lines_seen >= max_lines {
                line_limit_end = idx + 1;
                break;
            }
        }
    }

    let cap = line_limit_end.min(max_bytes);
    let mut end = floor_char_boundary(input, cap);

    // If we hit the byte cap mid-line and there is an earlier newline within `end`,
    // prefer ending on a clean line boundary unless the first line itself exceeds `max_bytes`.
    if end < line_limit_end {
        if let Some(nl) = input[..end].rfind('\n') {
            if nl > 0 {
                end = nl + 1;
            }
        }
    }
    end
}

fn compute_tail_start(
    input: &str,
    min_start: usize,
    max_bytes: usize,
    max_lines: usize,
) -> usize {
    if max_bytes == 0 || max_lines == 0 || min_start >= input.len() {
        return input.len();
    }

    let byte_bound_start = ceil_char_boundary(input, input.len().saturating_sub(max_bytes)).max(min_start);

    // Walk backwards from the end to find at most `max_lines` lines, stopping before `byte_bound_start`.
    let bytes = input.as_bytes();
    let mut pos = input.len();
    // Ignore a single trailing newline when counting lines from the end.
    if pos > byte_bound_start && bytes[pos - 1] == b'\n' {
        pos -= 1;
    }

    let mut lines_found = 0usize;
    let mut line_bound_start = byte_bound_start;
    while pos > byte_bound_start {
        pos -= 1;
        if bytes[pos] == b'\n' {
            lines_found += 1;
            if lines_found >= max_lines {
                line_bound_start = pos + 1;
                break;
            }
        }
    }

    let mut start = line_bound_start.max(byte_bound_start);
    // Prefer starting on a clean line boundary if we hit the byte cap mid-line.
    if start > line_bound_start && start < input.len() && bytes[start - 1] != b'\n' {
        if let Some(rel_nl) = input[start..].find('\n') {
            let candidate = start + rel_nl + 1;
            if candidate < input.len() {
                start = candidate;
            }
        }
    }

    ceil_char_boundary(input, start)
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn ceil_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_ansi_removes_csi_osc_and_normalizes_crlf() {
        let raw = "\x1b]0;Window Title\x07\x1b[31;1mError:\x1b[0m failed\r\n\x1b[2Kline two ✓\r\n";
        let clean = strip_ansi(raw);
        assert_eq!(clean, "Error: failed\nline two ✓\n");
    }

    #[test]
    fn truncate_bounded_enforces_byte_and_line_limits() {
        let many_lines: String = (0..400).map(|i| format!("line-{i:03}\n")).collect();
        let policy = TruncationPolicy::default();
        let (out, omitted) = truncate_bounded(&many_lines, &policy);
        assert!(omitted > 0);
        assert!(out.len() <= policy.max_bytes);
        assert!(out.lines().count() <= policy.max_lines);
        assert!(out.contains("line-000"));
        assert!(out.contains("line-399"));
        assert!(out.contains(&format!("[truncated {omitted} bytes]")));
    }

    #[test]
    fn truncate_bounded_handles_single_giant_utf8_line() {
        let giant = "é".repeat(15_000); // 30,000 bytes, 1 line
        let policy = TruncationPolicy::default();
        let (out, omitted) = truncate_bounded(&giant, &policy);
        assert!(omitted > 0);
        assert!(out.len() <= policy.max_bytes);
        assert!(out.lines().count() <= policy.max_lines);
        assert!(out.contains(&format!("[truncated {omitted} bytes]")));
    }
}
