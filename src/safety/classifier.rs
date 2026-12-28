use std::collections::VecDeque;
use std::path::{Component, Path, PathBuf};

use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use once_cell::sync::Lazy;
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::safety::catastrophic::{detect_catastrophic, detect_catastrophic_path, CatastrophicMatch};

/// Risk classification tier ordered from safest to most dangerous.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum RiskTier {
    ReadOnly,
    Mutating,
    Escalate,
    Catastrophic,
}

/// Workspace path containment outcome for `write_file` and redirect targets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PathContainment {
    InWorkspaceSafe,
    InWorkspaceSensitive { reason: String },
    OutsideWorkspace { reason: String },
}

impl PathContainment {
    pub fn is_safe_in_workspace(&self) -> bool {
        matches!(self, Self::InWorkspaceSafe)
    }

    pub fn reason(&self) -> Option<&str> {
        match self {
            Self::InWorkspaceSafe => None,
            Self::InWorkspaceSensitive { reason } | Self::OutsideWorkspace { reason } => {
                Some(reason.as_str())
            }
        }
    }
}

/// Full deterministic classification result for a shell command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandClassification {
    pub tier: RiskTier,
    pub is_remote_piped_or_obfuscated: bool,
    pub reasons: Vec<String>,
    pub catastrophic: Option<CatastrophicMatch>,
    pub unwrapped_layers: Vec<String>,
}

static RE_REMOTE_PIPE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r#"(?ix)
        \b(?:curl|wget|fetch|http|httpie|irm|invoke-restmethod|iwr|invoke-webrequest)\b
        [^;\n]*
        \|\s*(?:sudo\s+|env\s+)?(?:[^\s|;]+[/\\])?(?:ba|z|da|k|fi)?sh\b |
        \b(?:curl|wget|fetch|irm|invoke-restmethod|iwr|invoke-webrequest)\b
        [^;\n]*
        \|\s*(?:[^\s|;]+[/\\])?(?:python[23]?|perl|ruby|node|pwsh|powershell|iex|invoke-expression)\b
        "#,
    )
    .expect("valid remote pipe regex")
});

static RE_OBFUSCATED_EXEC: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r#"(?ix)
        (?:^|[\s;|&(])(?:
            (?:powershell|pwsh)(?:\.exe)?\b[^;\n|&]*\s-(?:e|en|enc|encodedcommand)\b |
            \b(?:iex|invoke-expression)\b |
            \beval\s+ |
            \bbase64\s+(?:-d|--decode)\b[^;\n]*\|\s*(?:[^\s|;]+[/\\])?(?:ba|z|da)?sh\b
        )
        "#,
    )
    .expect("valid obfuscated exec regex")
});

static RE_PRIV_ESCALATION: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r#"(?ix)
        (?:^|[\s;|&(])(?:
            sudo |
            doas |
            su |
            runas(?:\.exe)? |
            pkexec |
            gsudo(?:\.exe)?
        )\b |
        \bstart-process\b[^;\n|&]*-verb\s+["']?runas\b
        "#,
    )
    .expect("valid privilege escalation regex")
});

/// Decode a UTF-16LE base64 PowerShell `-EncodedCommand` payload.
pub fn decode_utf16le_base64(b64: &str) -> Option<String> {
    let cleaned: String = b64.chars().filter(|c| !c.is_whitespace()).collect();
    if cleaned.is_empty() {
        return None;
    }
    // Pad if omitted
    let mut padded = cleaned;
    while padded.len() % 4 != 0 {
        padded.push('=');
    }
    let bytes = STANDARD.decode(padded.as_bytes()).ok()?;
    if bytes.len() < 2 || bytes.len() % 2 != 0 {
        return None;
    }
    let u16s: Vec<u16> = bytes
        .chunks_exact(2)
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .collect();
    let decoded = String::from_utf16(&u16s).ok()?;
    let trimmed = decoded.trim_matches('\0').trim().to_string();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed)
    }
}

/// Strip one layer of matching outer quotes (`"..."` or `'...'`), and if double-quoted
/// and containing backslash-escaped quotes, perform a single-pass unescape of `\"` and `\\`.
fn strip_matching_quotes(s: &str) -> String {
    let t = s.trim();
    if t.len() >= 2 {
        if t.starts_with('\'') && t.ends_with('\'') {
            return t[1..t.len() - 1].to_string();
        }
        if t.starts_with('"') && t.ends_with('"') {
            let inner = &t[1..t.len() - 1];
            if inner.contains(r#"\""#) {
                let mut out = String::with_capacity(inner.len());
                let mut chars = inner.chars().peekable();
                while let Some(c) = chars.next() {
                    if c == '\\' {
                        match chars.peek() {
                            Some(&'"') => {
                                out.push('"');
                                chars.next();
                            }
                            Some(&'\\') => {
                                out.push('\\');
                                chars.next();
                            }
                            _ => out.push(c),
                        }
                    } else {
                        out.push(c);
                    }
                }
                return out;
            }
            return inner.to_string();
        }
    }
    t.to_string()
}

/// Quote-aware splitter for compound shell commands (`;`, `&&`, `||`, `|`, `&`, `\n`)
/// plus extraction of subshell `$(...)` and backtick `` `...` `` bodies (including inside double quotes).
pub fn split_compound_segments(command: &str) -> Vec<String> {
    let mut segments = Vec::new();
    let mut current = String::new();
    let chars: Vec<char> = command.chars().collect();
    let len = chars.len();
    let mut i = 0;
    let mut in_single = false;
    let mut in_double = false;

    while i < len {
        let ch = chars[i];

        // Handle escaping outside single quotes
        if ch == '\\' && !in_single && i + 1 < len {
            let next = chars[i + 1];
            current.push(ch);
            current.push(next);
            i += 2;
            continue;
        }

        if ch == '\'' && !in_double {
            in_single = !in_single;
            current.push(ch);
            i += 1;
            continue;
        }

        if ch == '"' && !in_single {
            in_double = !in_double;
            current.push(ch);
            i += 1;
            continue;
        }

        // Backtick subshell outside single quotes (works unquoted and inside double quotes)
        if ch == '`' && !in_single {
            if let Some(end_rel) = find_closing_backtick(&chars[i + 1..]) {
                let inner: String = chars[i + 1..i + 1 + end_rel].iter().collect();
                if !inner.trim().is_empty() {
                    segments.extend(split_compound_segments(&inner));
                }
                current.push('`');
                current.push_str(&inner);
                current.push('`');
                i = i + 1 + end_rel + 1;
                continue;
            }
        }

        // `$( ... )` subshell tracking (outside single quotes, including inside double quotes)
        if !in_single && ch == '$' && i + 1 < len && chars[i + 1] == '(' {
            if let Some(end_idx) = find_closing_subshell_paren(&chars, i + 2) {
                let inner: String = chars[i + 2..end_idx].iter().collect();
                if !inner.trim().is_empty() {
                    segments.extend(split_compound_segments(&inner));
                }
                current.push_str("$(");
                current.push_str(&inner);
                current.push(')');
                i = end_idx + 1;
                continue;
            }
        }

        // Top-level separators outside quotes
        if !in_single && !in_double {
            if ch == '\n' || ch == ';' {
                let trimmed = current.trim().to_string();
                if !trimmed.is_empty() {
                    segments.push(trimmed);
                }
                current.clear();
                i += 1;
                continue;
            }
            if ch == '&' {
                // Skip `2>&1` or `&>` redirection operators
                let prev = current.chars().last();
                let next = chars.get(i + 1).copied();
                if prev == Some('>') || next == Some('>') {
                    current.push(ch);
                    i += 1;
                    continue;
                }
                let trimmed = current.trim().to_string();
                if !trimmed.is_empty() {
                    segments.push(trimmed);
                }
                current.clear();
                if next == Some('&') {
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            if ch == '|' {
                let trimmed = current.trim().to_string();
                if !trimmed.is_empty() {
                    segments.push(trimmed);
                }
                current.clear();
                if i + 1 < len && chars[i + 1] == '|' {
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
        }

        current.push(ch);
        i += 1;
    }

    let trimmed = current.trim().to_string();
    if !trimmed.is_empty() {
        segments.push(trimmed);
    }
    segments
}

fn find_closing_backtick(slice: &[char]) -> Option<usize> {
    let mut k = 0;
    while k < slice.len() {
        if slice[k] == '\\' && k + 1 < slice.len() {
            k += 2;
            continue;
        }
        if slice[k] == '`' {
            return Some(k);
        }
        k += 1;
    }
    None
}

fn find_closing_subshell_paren_mode(
    chars: &[char],
    start: usize,
    escape_outside_quotes: bool,
) -> Option<usize> {
    let mut j = start;
    let mut depth: usize = 1;
    let mut sub_single = false;
    let mut sub_double = false;

    while j < chars.len() {
        let c = chars[j];
        if c == '\\' && !sub_single && j + 1 < chars.len() {
            let is_win_drive_slash = j > start && chars[j - 1] == ':';
            if (sub_double || escape_outside_quotes) && !is_win_drive_slash {
                j += 2;
                continue;
            }
        }
        if c == '\'' && !sub_double {
            sub_single = !sub_single;
            j += 1;
            continue;
        }
        if c == '"' && !sub_single {
            sub_double = !sub_double;
            j += 1;
            continue;
        }
        if !sub_single && !sub_double {
            if c == '(' {
                depth += 1;
            } else if c == ')' {
                depth -= 1;
                if depth == 0 {
                    return Some(j);
                }
            }
        }
        j += 1;
    }
    None
}

fn find_closing_subshell_paren(chars: &[char], start: usize) -> Option<usize> {
    find_closing_subshell_paren_mode(chars, start, true)
        .or_else(|| find_closing_subshell_paren_mode(chars, start, false))
}

#[derive(Debug, Clone)]
struct TokenSpan {
    text: String,
    raw_start: usize,
}

fn split_tokens_with_spans(input: &str) -> Vec<TokenSpan> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut token_start: Option<usize> = None;
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = input.char_indices().peekable();

    while let Some((idx, ch)) = chars.next() {
        if ch.is_whitespace() && !in_single && !in_double {
            if let Some(start) = token_start.take() {
                tokens.push(TokenSpan {
                    text: std::mem::take(&mut cur),
                    raw_start: start,
                });
            }
            continue;
        }

        if token_start.is_none() {
            token_start = Some(idx);
        }

        if ch == '\\' && !in_single {
            if let Some(&(_, next)) = chars.peek() {
                if matches!(next, '"' | '\'' | ' ' | '\\') && in_double {
                    cur.push(chars.next().unwrap().1);
                    continue;
                }
            }
            cur.push(ch);
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            continue;
        }
        cur.push(ch);
    }

    if let Some(start) = token_start {
        tokens.push(TokenSpan {
            text: cur,
            raw_start: start,
        });
    }
    tokens
}

fn has_enclosing_parens_mode(s: &str, backslash_escape: bool) -> bool {
    if !s.starts_with('(') || !s.ends_with(')') {
        return false;
    }
    let mut depth: usize = 0;
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = s.char_indices().peekable();
    while let Some((idx, ch)) = chars.next() {
        if backslash_escape && ch == '\\' && !in_single && in_double {
            let _ = chars.next();
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            continue;
        }
        if !in_single && !in_double {
            if ch == '(' {
                depth += 1;
            } else if ch == ')' {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return idx == s.len() - 1;
                }
            }
        }
    }
    false
}

fn has_enclosing_parens(s: &str) -> bool {
    has_enclosing_parens_mode(s, false) || has_enclosing_parens_mode(s, true)
}

fn try_unwrap_iex(trimmed: &str) -> Option<(String, bool)> {
    let lower = trimmed.to_ascii_lowercase();
    let kw_len = if lower.starts_with("invoke-expression") {
        "invoke-expression".len()
    } else if lower.starts_with("iex") {
        "iex".len()
    } else {
        return None;
    };
    let after_kw = &trimmed[kw_len..];
    let first_char = after_kw.chars().next()?;
    if !first_char.is_whitespace() && first_char != '(' {
        return None;
    }
    let rest = after_kw.trim();
    if rest.is_empty() {
        return None;
    }
    let inner = if rest.starts_with('(') && has_enclosing_parens(rest) {
        &rest[1..rest.len() - 1]
    } else {
        rest
    };
    let unquoted = strip_matching_quotes(inner);
    if unquoted.is_empty() {
        None
    } else {
        Some((unquoted, true))
    }
}

fn unwrap_powershell(trimmed: &str, tokens: &[TokenSpan]) -> Option<(String, bool)> {
    let mut i = 1;
    while i < tokens.len() {
        let lower = tokens[i].text.to_ascii_lowercase();
        if lower == "--" {
            if i + 1 < tokens.len() {
                let rest = &trimmed[tokens[i + 1].raw_start..];
                let unquoted = strip_matching_quotes(rest);
                if !unquoted.is_empty() {
                    return Some((unquoted, false));
                }
            }
            return None;
        }
        if lower.starts_with('-') {
            let flag_name = lower.split([':', '=']).next().unwrap_or(&lower);
            // `-EncodedCommand` (PowerShell matches unambiguous prefixes down to `-e`)
            if "-encodedcommand".starts_with(flag_name) && flag_name.len() >= 2 {
                if let Some((_, inline_val)) = tokens[i].text.split_once([':', '=']) {
                    if let Some(decoded) = decode_utf16le_base64(inline_val) {
                        return Some((decoded, true));
                    }
                } else if i + 1 < tokens.len() {
                    if let Some(decoded) = decode_utf16le_base64(&tokens[i + 1].text) {
                        return Some((decoded, true));
                    }
                }
                return None;
            }
            // `-Command` (unambiguous prefix down to `-c`)
            if "-command".starts_with(flag_name) && flag_name.len() >= 2 {
                if let Some((_, inline_val)) = tokens[i].text.split_once([':', '=']) {
                    let combined = if i + 1 < tokens.len() {
                        format!(
                            "{} {}",
                            inline_val,
                            trimmed[tokens[i + 1].raw_start..].trim()
                        )
                    } else {
                        strip_matching_quotes(inline_val)
                    };
                    if !combined.trim().is_empty() {
                        return Some((combined.trim().to_string(), false));
                    }
                } else if i + 1 < tokens.len() {
                    let rest = &trimmed[tokens[i + 1].raw_start..];
                    let unquoted = strip_matching_quotes(rest);
                    if !unquoted.is_empty() {
                        return Some((unquoted, false));
                    }
                }
                return None;
            }
            // `-File` runs a script file rather than an inline command
            if "-file".starts_with(flag_name) && flag_name.len() >= 2 {
                return None;
            }

            let has_inline_val = lower.contains(':') || lower.contains('=');
            let takes_value = !has_inline_val
                && (flag_name == "-ep"
                    || flag_name == "-wd"
                    || flag_name == "-of"
                    || flag_name == "-if"
                    || ("-executionpolicy".starts_with(flag_name) && flag_name.len() >= 3)
                    || ("-windowstyle".starts_with(flag_name) && flag_name.len() >= 2)
                    || ("-outputformat".starts_with(flag_name) && flag_name.len() >= 2)
                    || ("-inputformat".starts_with(flag_name) && flag_name.len() >= 2)
                    || ("-version".starts_with(flag_name) && flag_name.len() >= 2)
                    || ("-settingsfile".starts_with(flag_name) && flag_name.len() >= 3)
                    || ("-workingdirectory".starts_with(flag_name) && flag_name.len() >= 3)
                    || ("-configurationname".starts_with(flag_name) && flag_name.len() >= 4)
                    || ("-custompipename".starts_with(flag_name) && flag_name.len() >= 3));
            if takes_value {
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }

        // Positional inline command when `-Command` is omitted (skip `.ps1` script paths)
        if !lower.ends_with(".ps1") {
            let rest = &trimmed[tokens[i].raw_start..];
            let unquoted = strip_matching_quotes(rest);
            if !unquoted.is_empty() {
                return Some((unquoted, false));
            }
        }
        return None;
    }
    None
}

fn unwrap_posix_shell(trimmed: &str, tokens: &[TokenSpan]) -> Option<(String, bool)> {
    let mut i = 1;
    while i < tokens.len() {
        let tok = &tokens[i].text;
        let lower = tok.to_ascii_lowercase();
        if tok == "--" || !tok.starts_with('-') {
            return None;
        }
        if matches!(lower.as_str(), "-o" | "+o" | "--rcfile" | "--init-file") {
            i += 2;
            continue;
        }
        let is_c_flag =
            lower == "-c" || (!lower.starts_with("--") && lower[1..].contains('c'));
        if is_c_flag {
            if i + 1 < tokens.len() {
                let raw_next = &trimmed[tokens[i + 1].raw_start..];
                if raw_next.starts_with('"') || raw_next.starts_with('\'') {
                    if !tokens[i + 1].text.is_empty() {
                        return Some((tokens[i + 1].text.clone(), false));
                    }
                } else {
                    let unquoted = strip_matching_quotes(raw_next);
                    if !unquoted.is_empty() {
                        return Some((unquoted, false));
                    }
                }
            }
            return None;
        }
        i += 1;
    }
    None
}

fn unwrap_cmd(trimmed: &str, tokens: &[TokenSpan]) -> Option<(String, bool)> {
    let mut i = 1;
    while i < tokens.len() {
        let lower = tokens[i].text.to_ascii_lowercase();
        if lower == "/c" || lower == "/k" {
            if i + 1 < tokens.len() {
                let rest = &trimmed[tokens[i + 1].raw_start..];
                let unquoted = strip_matching_quotes(rest);
                if !unquoted.is_empty() {
                    return Some((unquoted, false));
                }
            }
            return None;
        }
        if lower.starts_with('/') {
            i += 1;
            continue;
        }
        return None;
    }
    None
}

/// Attempt one unwrapping step on a single segment, returning an optional inner command.
fn unwrap_single_layer(segment: &str) -> Option<(String, bool)> {
    let trimmed = segment.trim();
    if trimmed.is_empty() {
        return None;
    }

    // 1. iex / Invoke-Expression (including no-space `iex("...")` / `Invoke-Expression("...")`)
    if let Some(res) = try_unwrap_iex(trimmed) {
        return Some(res);
    }

    // 2. Executable/token-based wrappers (supports full directory prefixes on all platforms)
    let tokens = split_tokens_with_spans(trimmed);
    if tokens.is_empty() {
        return None;
    }
    let first_lower = tokens[0].text.to_ascii_lowercase();
    let bin = first_lower
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(&first_lower)
        .trim_end_matches(".exe");

    match bin {
        "powershell" | "pwsh" => return unwrap_powershell(trimmed, &tokens),
        "bash" | "sh" | "zsh" | "dash" | "ksh" | "ash" | "mksh" => {
            return unwrap_posix_shell(trimmed, &tokens)
        }
        "cmd" => return unwrap_cmd(trimmed, &tokens),
        "sudo" | "doas" | "nohup" | "command" | "time" | "nice" | "gsudo" => {
            if let Some(rest) = strip_prefix_wrapper_tokens(trimmed, &tokens, bin) {
                return Some((rest, false));
            }
        }
        "env" => {
            if let Some(rest) = strip_env_wrapper(trimmed, &tokens) {
                return Some((rest, false));
            }
        }
        _ => {}
    }

    None
}

fn strip_prefix_wrapper_tokens(
    input: &str,
    tokens: &[TokenSpan],
    wrapper: &str,
) -> Option<String> {
    let mut i = 1;
    while i < tokens.len() {
        let tok = &tokens[i].text;
        if tok.starts_with('-') {
            if tok == "--" {
                i += 1;
                break;
            }
            let takes_arg = matches!(
                (wrapper, tok.as_str()),
                ("sudo", "-u" | "-g" | "-C" | "-h" | "-p" | "-r" | "-t" | "-T" | "-D")
                    | ("doas", "-u" | "-C")
                    | ("nice", "-n")
            );
            i += if takes_arg { 2 } else { 1 };
            continue;
        }
        break;
    }

    if i >= tokens.len() {
        None
    } else {
        let rest = input[tokens[i].raw_start..].trim();
        if rest.is_empty() {
            None
        } else {
            Some(rest.to_string())
        }
    }
}

fn strip_env_wrapper(input: &str, tokens: &[TokenSpan]) -> Option<String> {
    let mut i = 1;
    while i < tokens.len() {
        let tok = &tokens[i].text;
        if tok == "--" {
            i += 1;
            break;
        }
        if tok == "-i" || tok == "-0" || tok == "--ignore-environment" {
            i += 1;
            continue;
        }
        if tok == "-u" || tok == "-C" {
            i += 2;
            continue;
        }
        if tok.contains('=') && !tok.starts_with('=') {
            i += 1;
            continue;
        }
        break;
    }

    if i >= tokens.len() {
        None
    } else {
        let rest = input[tokens[i].raw_start..].trim();
        if rest.is_empty() {
            None
        } else {
            Some(rest.to_string())
        }
    }
}

/// Recursively unwrap shell/elevation/encoding wrappers up to depth 32, returning all
/// discovered command layers plus whether any obfuscated wrapper was encountered.
pub fn unwrap_command_layers(command: &str) -> (Vec<String>, bool) {
    let mut layers = Vec::new();
    let mut obfuscated = false;
    let mut queue: VecDeque<(String, usize)> = VecDeque::new();
    queue.push_back((command.trim().to_string(), 0));

    while let Some((layer, depth)) = queue.pop_front() {
        if layer.is_empty() || layers.contains(&layer) || layers.len() >= 256 {
            continue;
        }
        layers.push(layer.clone());
        if depth >= 32 {
            continue;
        }

        // Split compound segments and inspect each for nested wrappers
        let segments = split_compound_segments(&layer);
        for seg in segments {
            if seg != layer && !layers.contains(&seg) {
                if let Some((inner, is_obf)) = unwrap_single_layer(&seg) {
                    if is_obf {
                        obfuscated = true;
                    }
                    queue.push_back((inner, depth + 1));
                }
            }
        }

        if let Some((inner, is_obf)) = unwrap_single_layer(&layer) {
            if is_obf {
                obfuscated = true;
            }
            queue.push_back((inner, depth + 1));
        }
    }

    (layers, obfuscated)
}

/// Minimal quote-aware tokenizer for classifying a single command segment.
fn shell_words_simple(input: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = input.chars().peekable();

    while let Some(ch) = chars.next() {
        if ch == '\\' && !in_single {
            if let Some(&next) = chars.peek() {
                // Only treat as escape if escaping quote/space/backslash; preserve Windows paths
                if matches!(next, '"' | '\'' | ' ' | '\\') && in_double {
                    cur.push(chars.next().unwrap());
                    continue;
                }
            }
            cur.push(ch);
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            continue;
        }
        if ch.is_whitespace() && !in_single && !in_double {
            if !cur.is_empty() {
                words.push(std::mem::take(&mut cur));
            }
            continue;
        }
        cur.push(ch);
    }
    if !cur.is_empty() {
        words.push(cur);
    }
    words
}

/// Classify a complete command (unwrapping wrappers, splitting compound segments,
/// checking catastrophic rules, read-only vs mutating vs escalation, and redirect targets).
pub fn classify_command(command: &str, cwd: &Path) -> CommandClassification {
    let (layers, mut is_remote_piped_or_obfuscated) = unwrap_command_layers(command);
    let mut highest = RiskTier::ReadOnly;
    let mut reasons = Vec::new();
    let mut catastrophic = None;

    // Evaluate raw command and every unwrapped layer
    for layer in &layers {
        if let Some(cat) = detect_catastrophic(layer) {
            catastrophic = Some(cat.clone());
            highest = RiskTier::Catastrophic;
            reasons.push(cat.reason);
            break;
        }

        if RE_REMOTE_PIPE.is_match(layer) {
            is_remote_piped_or_obfuscated = true;
            if highest < RiskTier::Escalate {
                highest = RiskTier::Escalate;
            }
            reasons.push("Remote-piped script execution detected".to_string());
        }

        if RE_OBFUSCATED_EXEC.is_match(layer) {
            is_remote_piped_or_obfuscated = true;
            if highest < RiskTier::Escalate {
                highest = RiskTier::Escalate;
            }
            reasons.push("Obfuscated or dynamic script execution detected".to_string());
        }

        if RE_PRIV_ESCALATION.is_match(layer) {
            if highest < RiskTier::Escalate {
                highest = RiskTier::Escalate;
            }
            reasons.push("Privilege elevation command detected".to_string());
        }

        // Check each compound segment within this layer
        let segments = split_compound_segments(layer);
        for seg in segments {
            if let Some(cat) = detect_catastrophic(&seg) {
                catastrophic = Some(cat.clone());
                highest = RiskTier::Catastrophic;
                reasons.push(cat.reason);
                break;
            }

            let (seg_tier, seg_reasons, seg_obf) = classify_single_segment(&seg, cwd);
            if seg_obf {
                is_remote_piped_or_obfuscated = true;
            }
            if seg_tier == RiskTier::Catastrophic && catastrophic.is_none() {
                let reason = seg_reasons
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "Catastrophic path or command target detected".to_string());
                catastrophic = Some(CatastrophicMatch {
                    pattern: "catastrophic_path_target",
                    reason,
                });
            }
            if seg_tier > highest {
                highest = seg_tier;
            }
            reasons.extend(seg_reasons);
            if highest == RiskTier::Catastrophic {
                break;
            }
        }

        if highest == RiskTier::Catastrophic {
            break;
        }
    }

    reasons.sort();
    reasons.dedup();

    CommandClassification {
        tier: highest,
        is_remote_piped_or_obfuscated,
        reasons,
        catastrophic,
        unwrapped_layers: layers,
    }
}

fn classify_single_segment(seg: &str, cwd: &Path) -> (RiskTier, Vec<String>, bool) {
    let trimmed = seg.trim();
    if trimmed.is_empty() {
        return (RiskTier::ReadOnly, Vec::new(), false);
    }

    let mut tier = RiskTier::ReadOnly;
    let mut reasons = Vec::new();
    let mut is_obf = false;

    let canon_cwd = canonicalize_base(cwd);

    // 1. Check redirects / file-writing cmdlets inside segment
    for raw_target in extract_redirect_and_cmdlet_targets(trimmed) {
        // Ignore stream merges like `2>&1` or `/dev/null` or `NUL`
        if raw_target.starts_with('&')
            || raw_target == "/dev/null"
            || raw_target.eq_ignore_ascii_case("nul")
        {
            continue;
        }
        let target_path = Path::new(&raw_target);
        let (resolved_target, _) = resolve_canonical_lexical(target_path, &canon_cwd);
        if let Some(cat) = detect_catastrophic_path(target_path)
            .or_else(|| detect_catastrophic_path(&resolved_target))
        {
            return (RiskTier::Catastrophic, vec![cat.reason], is_obf);
        }
        match check_workspace_write_path(target_path, cwd) {
            PathContainment::InWorkspaceSafe => {
                if tier < RiskTier::Mutating {
                    tier = RiskTier::Mutating;
                }
                reasons.push(format!("File redirect/write inside workspace: {raw_target}"));
            }
            PathContainment::InWorkspaceSensitive { reason }
            | PathContainment::OutsideWorkspace { reason } => {
                if tier < RiskTier::Escalate {
                    tier = RiskTier::Escalate;
                }
                reasons.push(reason);
            }
        }
    }

    // Also detect generic `>` / `>>` / `Out-File` / `Set-Content` / `Tee-Object` even if target regex missed
    if has_shell_redirect_or_write_cmdlet(trimmed) && tier < RiskTier::Mutating {
        tier = RiskTier::Mutating;
        reasons.push("Output redirection or file-writing cmdlet detected".to_string());
    }

    // 2. Tokenize command (skip leading `VAR=val` env assignments)
    let words = shell_words_simple(trimmed);
    let mut idx = 0;
    while idx < words.len() && words[idx].contains('=') && !words[idx].starts_with('=') {
        idx += 1;
    }
    if idx >= words.len() {
        return (tier, reasons, is_obf);
    }

    let cmd_raw = &words[idx];
    let cmd_lower = cmd_raw.to_ascii_lowercase();
    let bin = cmd_lower
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(&cmd_lower)
        .trim_end_matches(".exe");
    let args = &words[idx + 1..];
    let args_lower: Vec<String> = args.iter().map(|a| a.to_ascii_lowercase()).collect();

    // Check obfuscated/privilege wrappers directly at segment head
    if matches!(
        bin,
        "sudo" | "doas" | "su" | "runas" | "pkexec" | "gsudo"
    ) {
        if tier < RiskTier::Escalate {
            tier = RiskTier::Escalate;
        }
        reasons.push(format!("Privilege elevation via '{bin}'"));
    }
    if matches!(bin, "iex" | "invoke-expression" | "eval") {
        is_obf = true;
        if tier < RiskTier::Escalate {
            tier = RiskTier::Escalate;
        }
        reasons.push(format!("Dynamic script evaluation via '{bin}'"));
    }
    if matches!(bin, "powershell" | "pwsh")
        && args_lower.iter().any(|a| {
            let flag = a.split([':', '=']).next().unwrap_or(a.as_str());
            "-encodedcommand".starts_with(flag) && flag.len() >= 2
        })
    {
        is_obf = true;
        if tier < RiskTier::Escalate {
            tier = RiskTier::Escalate;
        }
        reasons.push("PowerShell -EncodedCommand detected".to_string());
    }

    // Genuine single/subcommand documentation lookups (`--help`, `-h`, `/?`)
    // without mutating/install/exec/redirect/interpreter-execution flags.
    if is_genuine_help_lookup(bin, &args_lower, tier) {
        return (tier, reasons, is_obf);
    }

    // Specific command family classification (including read-only traps!)
    let (cmd_tier, cmd_reason) = match bin {
        // Explicit read-only commands
        "man" | "get-help" | "help" | "ls" | "dir" | "get-childitem" | "gci" | "cat"
        | "get-content" | "gc" | "head" | "tail" | "less" | "more" | "grep" | "rg" | "ripgrep"
        | "select-string" | "sls" | "where-object" | "select-object" | "sort-object"
        | "measure-object" | "format-table" | "format-list" | "pwd" | "get-location" | "echo"
        | "write-output" | "printf" | "whoami" | "id" | "uname" | "hostname" | "date"
        | "uptime" | "df" | "du" | "free" | "ps" | "get-process" | "get-service" | "which"
        | "where" | "type" | "get-command" | "gcm" | "get-startapps" | "env" | "printenv"
        | "test-path" | "resolve-path" | "stat" | "wc" | "file" | "sha256sum" | "md5sum"
        | "get-filehash" | "true" | "false" | "tree" | "findstr" | "systeminfo"
        | "lsb_release" | "rustc" => (RiskTier::ReadOnly, None),

        // `find` trap: `-delete`, `-exec`, `-execdir`, `-ok`, `-okdir`, `-fprint`, `-fprintf`, `-fls`
        "find" => {
            if args_lower.iter().any(|a| {
                matches!(
                    a.as_str(),
                    "-delete" | "-exec" | "-execdir" | "-ok" | "-okdir" | "-fprint" | "-fprintf"
                        | "-fls"
                )
            }) {
                (
                    RiskTier::Mutating,
                    Some("`find` with mutating/exec flag (-delete/-exec)".to_string()),
                )
            } else {
                (RiskTier::ReadOnly, None)
            }
        }

        // `sed` trap: `-i` / `--in-place`
        "sed" => {
            if args_lower.iter().any(|a| {
                a == "-i" || a.starts_with("-i") || a == "--in-place" || a.starts_with("--in-place=")
            }) {
                (
                    RiskTier::Mutating,
                    Some("`sed -i` in-place file modification".to_string()),
                )
            } else {
                (RiskTier::ReadOnly, None)
            }
        }

        // `awk` trap: `system(`
        "awk" | "gawk" => {
            if trimmed.to_ascii_lowercase().contains("system(") {
                (
                    RiskTier::Mutating,
                    Some("`awk` executing external commands via system()".to_string()),
                )
            } else {
                (RiskTier::ReadOnly, None)
            }
        }

        // `git` subcommands
        "git" => classify_git(&args_lower),

        // Package managers (read-only list/show/search vs install/uninstall/upgrade)
        "winget" => classify_winget(&args_lower),
        "choco" | "scoop" => {
            if args_lower
                .first()
                .is_some_and(|s| matches!(s.as_str(), "list" | "search" | "info" | "status"))
            {
                (RiskTier::ReadOnly, None)
            } else {
                (
                    RiskTier::Escalate,
                    Some(format!("Package management operation via '{bin}'")),
                )
            }
        }
        "apt" | "apt-get" | "dnf" | "yum" | "zypper" => {
            if args_lower.first().is_some_and(|s| {
                matches!(
                    s.as_str(),
                    "list" | "search" | "show" | "info" | "policy" | "check"
                )
            }) {
                (RiskTier::ReadOnly, None)
            } else {
                (
                    RiskTier::Escalate,
                    Some(format!("System package management via '{bin}'")),
                )
            }
        }
        "apt-cache" | "dpkg-query" => (RiskTier::ReadOnly, None),
        "dpkg" => {
            if args_lower
                .iter()
                .any(|a| matches!(a.as_str(), "-l" | "-s" | "--list" | "--status" | "-p"))
            {
                (RiskTier::ReadOnly, None)
            } else {
                (
                    RiskTier::Escalate,
                    Some("Package state change via `dpkg`".to_string()),
                )
            }
        }
        "rpm" => {
            if args_lower
                .iter()
                .any(|a| a.starts_with("-q") || a == "--query")
            {
                (RiskTier::ReadOnly, None)
            } else {
                (
                    RiskTier::Escalate,
                    Some("Package state change via `rpm`".to_string()),
                )
            }
        }
        "pacman" => {
            if args_lower
                .iter()
                .any(|a| a.starts_with("-q") || a == "-ss" || a == "-si")
            {
                (RiskTier::ReadOnly, None)
            } else {
                (
                    RiskTier::Escalate,
                    Some("Package state change via `pacman`".to_string()),
                )
            }
        }
        "flatpak" => {
            if args_lower
                .first()
                .is_some_and(|s| matches!(s.as_str(), "list" | "info" | "search"))
            {
                (RiskTier::ReadOnly, None)
            } else {
                (
                    RiskTier::Escalate,
                    Some("Flatpak package modification".to_string()),
                )
            }
        }
        "pip" | "pip3" => {
            if args_lower
                .first()
                .is_some_and(|s| matches!(s.as_str(), "list" | "show" | "freeze" | "check"))
            {
                (RiskTier::ReadOnly, None)
            } else if args_lower
                .first()
                .is_some_and(|s| matches!(s.as_str(), "install" | "uninstall" | "download"))
            {
                (
                    RiskTier::Escalate,
                    Some(format!("Python package modification via '{bin}'")),
                )
            } else {
                (RiskTier::Mutating, Some(format!("Command '{bin}'")))
            }
        }
        "cargo" => match args_lower.first().map(String::as_str) {
            Some("install" | "uninstall") => (
                RiskTier::Escalate,
                Some("Package installation/removal via `cargo`".to_string()),
            ),
            Some("check" | "test" | "metadata" | "tree" | "version" | "--version") => {
                (RiskTier::ReadOnly, None)
            }
            _ => (RiskTier::Mutating, Some("Cargo workspace command".to_string())),
        },
        "npm" | "pnpm" | "yarn" => {
            if args_lower
                .first()
                .is_some_and(|s| matches!(s.as_str(), "list" | "ls" | "view" | "info" | "outdated"))
            {
                (RiskTier::ReadOnly, None)
            } else if args_lower.iter().any(|a| a == "-g" || a == "--global")
                || args_lower
                    .first()
                    .is_some_and(|s| matches!(s.as_str(), "install" | "i" | "uninstall" | "add"))
            {
                (
                    RiskTier::Escalate,
                    Some(format!("Package installation/modification via '{bin}'")),
                )
            } else {
                (RiskTier::Mutating, Some(format!("Command '{bin}'")))
            }
        }
        "brew" => {
            if args_lower
                .first()
                .is_some_and(|s| matches!(s.as_str(), "list" | "info" | "search" | "deps"))
            {
                (RiskTier::ReadOnly, None)
            } else {
                (
                    RiskTier::Escalate,
                    Some("Homebrew package modification".to_string()),
                )
            }
        }

        // Wrapper commands that may not have unwrapped further (e.g. standalone `powershell ...`)
        "powershell" | "pwsh" | "cmd" | "bash" | "sh" | "zsh" => (
            RiskTier::Mutating,
            Some(format!("Shell sub-invocation '{bin}'")),
        ),

        // Any other command defaults to Mutating (not auto-approved in Auto mode)
        _ => (
            RiskTier::Mutating,
            Some(format!("Mutating or unclassified command '{bin}'")),
        ),
    };

    if cmd_tier > tier {
        tier = cmd_tier;
    }
    if let Some(r) = cmd_reason {
        reasons.push(r);
    }

    (tier, reasons, is_obf)
}

fn classify_git(args: &[String]) -> (RiskTier, Option<String>) {
    let sub = args.first().map(String::as_str).unwrap_or("");
    match sub {
        "status" | "log" | "diff" | "show" | "describe" | "rev-parse" | "ls-files"
        | "ls-tree" | "blame" | "shortlog" => (RiskTier::ReadOnly, None),
        "branch" => {
            if args
                .iter()
                .any(|a| matches!(a.as_str(), "-d" | "-m" | "--delete" | "--move" | "-f"))
            {
                (
                    RiskTier::Mutating,
                    Some("`git branch` deletion or rename".to_string()),
                )
            } else {
                (RiskTier::ReadOnly, None)
            }
        }
        "remote" => {
            if args
                .get(1)
                .is_some_and(|s| matches!(s.as_str(), "add" | "remove" | "rm" | "set-url" | "rename"))
            {
                (RiskTier::Mutating, Some("`git remote` mutation".to_string()))
            } else {
                (RiskTier::ReadOnly, None)
            }
        }
        "push" => (
            RiskTier::Escalate,
            Some("`git push` modifies remote repository".to_string()),
        ),
        "reset" => {
            if args.iter().any(|a| a == "--hard") {
                (
                    RiskTier::Escalate,
                    Some("`git reset --hard` discards uncommitted changes".to_string()),
                )
            } else {
                (RiskTier::Mutating, Some("`git reset`".to_string()))
            }
        }
        "clean" => (
            RiskTier::Escalate,
            Some("`git clean` deletes untracked files".to_string()),
        ),
        _ => (RiskTier::Mutating, Some(format!("`git {sub}`"))),
    }
}

fn classify_winget(args: &[String]) -> (RiskTier, Option<String>) {
    let sub = args.first().map(String::as_str).unwrap_or("");
    match sub {
        "list" | "show" | "search" | "features" | "--version" | "-v" => (RiskTier::ReadOnly, None),
        "install" | "uninstall" | "upgrade" | "source" | "settings" => (
            RiskTier::Escalate,
            Some(format!("`winget {sub}` package/system modification")),
        ),
        _ => (RiskTier::Mutating, Some(format!("`winget {sub}`"))),
    }
}

fn extract_redirect_and_cmdlet_targets(seg: &str) -> Vec<String> {
    let mut targets = Vec::new();

    // 1. Quote-aware shell redirections (`>`, `>>`, `1>`, `2>`, `&>`, etc.)
    let chars: Vec<char> = seg.chars().collect();
    let len = chars.len();
    let mut in_single = false;
    let mut in_double = false;
    let mut i = 0;
    while i < len {
        let ch = chars[i];
        if ch == '\\' && !in_single && i + 1 < len {
            i += 2;
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            i += 1;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            i += 1;
            continue;
        }
        if ch == '>' && !in_single && !in_double {
            let mut j = i + 1;
            if j < len && chars[j] == '>' {
                j += 1;
            }
            while j < len && chars[j].is_whitespace() {
                j += 1;
            }
            if j < len {
                let (tok, next_idx) = read_redirect_token(&chars, j);
                if !tok.is_empty() {
                    targets.push(tok);
                }
                i = next_idx;
                continue;
            }
        }
        i += 1;
    }

    // 2. Write cmdlets (`Out-File`, `Set-Content`, `Add-Content`, `Tee-Object`, `tee`)
    let words = shell_words_simple(seg);
    let mut idx = 0;
    while idx < words.len() && words[idx].contains('=') && !words[idx].starts_with('=') {
        idx += 1;
    }
    if idx < words.len() {
        let cmd_lower = words[idx].to_ascii_lowercase();
        let bin = cmd_lower
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or(&cmd_lower)
            .trim_end_matches(".exe");

        if matches!(
            bin,
            "out-file" | "set-content" | "add-content" | "tee-object" | "tee"
        ) {
            targets.extend(extract_write_cmdlet_targets(bin, &words[idx + 1..]));
        }
    }

    targets
}

fn read_redirect_token(chars: &[char], start: usize) -> (String, usize) {
    let mut out = String::new();
    let mut j = start;
    let first = chars[j];
    if first == '"' || first == '\'' {
        let quote = first;
        j += 1;
        while j < chars.len() {
            let c = chars[j];
            if c == '\\' && quote == '"' && j + 1 < chars.len() {
                out.push(chars[j + 1]);
                j += 2;
                continue;
            }
            if c == quote {
                j += 1;
                break;
            }
            out.push(c);
            j += 1;
        }
        return (out, j);
    }

    while j < chars.len() {
        let c = chars[j];
        if c.is_whitespace() || matches!(c, ';' | '|' | '&') {
            break;
        }
        out.push(c);
        j += 1;
    }
    (out, j)
}

fn extract_write_cmdlet_targets(bin: &str, args: &[String]) -> Vec<String> {
    let mut explicit_targets = Vec::new();
    let mut positional_targets = Vec::new();
    let mut after_double_dash = false;
    let mut i = 0;

    while i < args.len() {
        let arg = &args[i];
        let lower = arg.to_ascii_lowercase();

        if !after_double_dash && arg == "--" {
            after_double_dash = true;
            i += 1;
            continue;
        }

        if !after_double_dash && arg.starts_with('-') {
            if let Some((flag_part, inline_val)) = lower.split_once(':').or_else(|| lower.split_once('=')) {
                let raw_val = arg
                    .split_once(':')
                    .or_else(|| arg.split_once('='))
                    .map(|(_, v)| v)
                    .unwrap_or(inline_val);
                if matches!(
                    flag_part,
                    "-filepath" | "-path" | "-literalpath" | "-pspath" | "-lp"
                ) && !raw_val.is_empty()
                {
                    explicit_targets.push(raw_val.to_string());
                }
                i += 1;
                continue;
            }

            if matches!(
                lower.as_str(),
                "-filepath" | "-path" | "-literalpath" | "-pspath" | "-lp"
            ) {
                if i + 1 < args.len() {
                    explicit_targets.push(args[i + 1].clone());
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }

            // PowerShell value-taking flags that do NOT hold the target file path
            let takes_non_path_value = matches!(
                lower.as_str(),
                "-encoding"
                    | "-width"
                    | "-value"
                    | "-inputobject"
                    | "-stream"
                    | "-credential"
                    | "-filter"
                    | "-include"
                    | "-exclude"
                    | "-delimiter"
                    | "-newline"
                    | "-variable"
                    | "-outvariable"
                    | "-ov"
                    | "-errorvariable"
                    | "-ev"
                    | "-warningvariable"
                    | "-wv"
                    | "-informationvariable"
                    | "-iv"
                    | "-erroraction"
                    | "-ea"
                    | "-warningaction"
                    | "-wa"
                    | "-informationaction"
                    | "-infa"
                    | "-progressaction"
                    | "--output-error"
            );
            if takes_non_path_value {
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }

        positional_targets.push(arg.clone());
        i += 1;
    }

    if !explicit_targets.is_empty() {
        return explicit_targets;
    }

    if bin == "tee" {
        positional_targets
    } else {
        positional_targets.into_iter().take(1).collect()
    }
}

fn is_genuine_help_lookup(bin: &str, args_lower: &[String], current_tier: RiskTier) -> bool {
    if current_tier > RiskTier::ReadOnly {
        return false;
    }
    if !args_lower
        .iter()
        .any(|a| a == "--help" || a == "-h" || a == "/?")
    {
        return false;
    }
    if matches!(
        bin,
        "sudo" | "doas" | "su" | "runas" | "pkexec" | "gsudo" | "iex" | "invoke-expression" | "eval"
    ) {
        return false;
    }

    // Single help flag: e.g. `cargo --help`, `python3 --help`, `robocopy /?`
    if args_lower.len() == 1 {
        return true;
    }

    // Never allow extra flags alongside help (`-c`, `-e`, `-y`, `-R`, `-Recurse`, `-Command`, etc.)
    // or interpreters with positional script arguments before `--help` (e.g. `python3 evil.py --help`).
    let is_interpreter = matches!(
        bin,
        "python"
            | "python2"
            | "python3"
            | "perl"
            | "ruby"
            | "node"
            | "deno"
            | "bun"
            | "php"
            | "lua"
            | "bash"
            | "sh"
            | "zsh"
            | "dash"
            | "ksh"
            | "cmd"
            | "powershell"
            | "pwsh"
    );
    if is_interpreter {
        return false;
    }

    let Some(last) = args_lower.last() else {
        return false;
    };
    if !matches!(last.as_str(), "--help" | "-h" | "/?") {
        return false;
    }

    let subcommands = &args_lower[..args_lower.len() - 1];
    if subcommands.len() > 2 {
        return false;
    }

    subcommands.iter().all(|s| {
        !s.is_empty()
            && !s.starts_with('-')
            && !s.starts_with('/')
            && s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    })
}

fn has_shell_redirect_or_write_cmdlet(seg: &str) -> bool {
    let lower = seg.to_ascii_lowercase();
    if lower.contains("out-file")
        || lower.contains("set-content")
        || lower.contains("add-content")
        || lower.contains("tee-object")
    {
        return true;
    }

    // Check unquoted `>` outside harmless stream sinks (`>&1`, `>&2`, `>/dev/null`, `>NUL`)
    let chars: Vec<char> = seg.chars().collect();
    let mut in_single = false;
    let mut in_double = false;
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch == '\'' && !in_double {
            in_single = !in_single;
        } else if ch == '"' && !in_single {
            in_double = !in_double;
        } else if ch == '>' && !in_single && !in_double {
            let mut j = i + 1;
            if chars.get(j) == Some(&'>') {
                j += 1;
            }
            while chars.get(j).is_some_and(|c| c.is_whitespace()) {
                j += 1;
            }
            let target_rest: String = chars[j..].iter().collect();
            let target_tok = target_rest
                .split_whitespace()
                .next()
                .unwrap_or("")
                .trim_matches(|c| c == '"' || c == '\'');
            let is_benign_sink = target_tok == "&1"
                || target_tok == "&2"
                || target_tok == "/dev/null"
                || target_tok.eq_ignore_ascii_case("nul");
            if !is_benign_sink {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Strip Windows verbatim prefix `\\?\` or `\??\` and normalize drive letter to uppercase for comparison.
fn normalize_platform_path(p: &Path) -> PathBuf {
    let s = p.to_string_lossy();
    let stripped = if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{rest}")
    } else if let Some(rest) = s.strip_prefix(r"\\?\") {
        rest.to_string()
    } else if let Some(rest) = s.strip_prefix(r"\??\UNC\") {
        format!(r"\\{rest}")
    } else if let Some(rest) = s.strip_prefix(r"\??\") {
        rest.to_string()
    } else {
        s.to_string()
    };

    // Uppercase Windows drive prefix if present
    let bytes = stripped.as_bytes();
    if bytes.len() >= 2 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic() {
        let mut out = String::with_capacity(stripped.len());
        out.push((bytes[0] as char).to_ascii_uppercase());
        out.push_str(&stripped[1..]);
        return PathBuf::from(out);
    }

    PathBuf::from(stripped)
}

#[cfg_attr(windows, allow(dead_code))]
fn normalize_backslash_to_forward_slash(path: &Path) -> PathBuf {
    let raw = path.to_string_lossy();
    if raw.contains('\\') {
        PathBuf::from(raw.replace('\\', "/"))
    } else {
        path.to_path_buf()
    }
}

/// Normalize Windows-style backslash separators into `/` on non-Windows targets
/// so cross-platform safety checks never treat `\` as a literal filename byte.
fn normalize_separators_for_safety(path: &Path) -> PathBuf {
    #[cfg(not(windows))]
    {
        normalize_backslash_to_forward_slash(path)
    }
    #[cfg(windows)]
    {
        path.to_path_buf()
    }
}

fn is_windows_drive_or_unc(path: &Path) -> bool {
    let s = path.to_string_lossy();
    let bytes = s.as_bytes();
    let has_drive = bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':';
    let has_unc = s.starts_with(r"\\") || s.starts_with("//");
    has_drive || has_unc
}

/// Resolve a path relative to `base` (when relative) component-by-component,
/// canonicalizing existing directories/symlinks and tracking lexical `..`.
pub fn resolve_canonical_lexical(path: &Path, base: &Path) -> (PathBuf, bool) {
    let norm_path = normalize_separators_for_safety(path);
    let norm_base = normalize_separators_for_safety(base);
    let treat_as_external_win_path = cfg!(not(windows)) && is_windows_drive_or_unc(&norm_path);
    let combined = if norm_path.is_absolute() || treat_as_external_win_path {
        norm_path
    } else {
        norm_base.join(&norm_path)
    };

    let mut cur = PathBuf::new();
    let mut escaped_root = false;

    for comp in combined.components() {
        match comp {
            Component::Prefix(pref) => {
                cur.push(pref.as_os_str());
            }
            Component::RootDir => {
                cur.push(comp.as_os_str());
            }
            Component::CurDir => {}
            Component::ParentDir => {
                if treat_as_external_win_path && cur.components().count() <= 1 {
                    escaped_root = true;
                } else {
                    if let Ok(canon) = std::fs::canonicalize(&cur) {
                        cur = normalize_platform_path(&canon);
                    }
                    if !cur.pop() {
                        escaped_root = true;
                    }
                }
            }
            Component::Normal(seg) => {
                cur.push(seg);
                if let Ok(meta) = std::fs::symlink_metadata(&cur) {
                    if let Ok(canon) = std::fs::canonicalize(&cur) {
                        cur = normalize_platform_path(&canon);
                    } else if meta.file_type().is_symlink() {
                        // Dangling or permission-restricted symlink/junction: resolve link target!
                        if let Ok(target) = std::fs::read_link(&cur) {
                            let parent = cur.parent().unwrap_or_else(|| Path::new("/"));
                            let (resolved, esc) = resolve_canonical_lexical(&target, parent);
                            cur = resolved;
                            if esc {
                                escaped_root = true;
                            }
                        }
                    }
                }
            }
        }
    }

    (normalize_platform_path(&cur), escaped_root)
}

pub fn canonicalize_base(cwd: &Path) -> PathBuf {
    let norm = normalize_platform_path(cwd);
    if let Ok(canon) = std::fs::canonicalize(&norm) {
        normalize_platform_path(&canon)
    } else {
        resolve_canonical_lexical(&norm, &norm).0
    }
}

/// Check if `target` is contained within `base` (case-insensitive on Windows).
fn path_starts_with_platform(target: &Path, base: &Path) -> bool {
    #[cfg(windows)]
    {
        let t_comps: Vec<String> = target
            .components()
            .map(|c| c.as_os_str().to_string_lossy().to_ascii_lowercase())
            .collect();
        let b_comps: Vec<String> = base
            .components()
            .map(|c| c.as_os_str().to_string_lossy().to_ascii_lowercase())
            .collect();
        t_comps.len() >= b_comps.len() && t_comps[..b_comps.len()] == b_comps[..]
    }
    #[cfg(not(windows))]
    {
        target.starts_with(base)
    }
}

fn strip_prefix_platform(target: &Path, base: &Path) -> Option<PathBuf> {
    if !path_starts_with_platform(target, base) {
        return None;
    }
    let b_len = base.components().count();
    let rel: PathBuf = target.components().skip(b_len).collect();
    Some(rel)
}

/// Canonical + lexical `cwd` containment check for `write_file` and redirect targets.
/// Detects `..` traversal, symlink escapes outside `cwd`, system paths, and sensitive
/// workspace subpaths (`.git/hooks`, `.git/config`, `.env`, `.env.*`, `.ssh`).
pub fn check_workspace_write_path(path: &Path, cwd: &Path) -> PathContainment {
    let canon_cwd = canonicalize_base(cwd);
    let (resolved_target, escaped_root) = resolve_canonical_lexical(path, &canon_cwd);

    if escaped_root {
        return PathContainment::OutsideWorkspace {
            reason: format!(
                "Write path '{}' escapes filesystem root via '..' traversal",
                path.display()
            ),
        };
    }

    // Check explicit system directories even if cwd happens to be `/`
    let target_slash = resolved_target
        .to_string_lossy()
        .replace('\\', "/")
        .to_ascii_lowercase();
    if is_system_directory_path(&target_slash) {
        return PathContainment::OutsideWorkspace {
            reason: format!(
                "Write path '{}' targets protected system directory",
                path.display()
            ),
        };
    }

    let Some(rel) = strip_prefix_platform(&resolved_target, &canon_cwd) else {
        return PathContainment::OutsideWorkspace {
            reason: format!(
                "Write path '{}' resolves to '{}' which is outside workspace '{}'",
                path.display(),
                resolved_target.display(),
                canon_cwd.display()
            ),
        };
    };

    // Check sensitive workspace subpaths
    let rel_parts: Vec<String> = rel
        .components()
        .filter_map(|c| match c {
            Component::Normal(s) => Some(s.to_string_lossy().to_ascii_lowercase()),
            _ => None,
        })
        .collect();

    if rel_parts.first().is_some_and(|p| p == ".git") {
        if rel_parts.get(1).is_some_and(|p| p == "hooks" || p == "config") {
            return PathContainment::InWorkspaceSensitive {
                reason: format!(
                    "Write path '{}' targets sensitive git path (.git/hooks or .git/config)",
                    path.display()
                ),
            };
        }
    }

    if rel_parts.iter().any(|p| p == ".ssh") {
        return PathContainment::InWorkspaceSensitive {
            reason: format!("Write path '{}' targets sensitive .ssh directory", path.display()),
        };
    }

    if let Some(file_name) = rel_parts.last() {
        if file_name == ".env" || file_name.starts_with(".env.") {
            return PathContainment::InWorkspaceSensitive {
                reason: format!("Write path '{}' targets sensitive .env file", path.display()),
            };
        }
    }

    PathContainment::InWorkspaceSafe
}

fn is_system_directory_path(lower_slash: &str) -> bool {
    let without_drive = if lower_slash.len() >= 3
        && lower_slash.as_bytes()[0].is_ascii_alphabetic()
        && lower_slash.as_bytes()[1] == b':'
        && lower_slash.as_bytes()[2] == b'/'
    {
        &lower_slash[2..]
    } else {
        lower_slash
    };
    let prefixes = [
        "/etc",
        "/usr",
        "/bin",
        "/sbin",
        "/lib",
        "/lib64",
        "/boot",
        "/sys",
        "/proc",
        "/dev",
        "/windows",
        "/program files",
        "/program files (x86)",
        "/programdata",
    ];
    prefixes
        .iter()
        .any(|p| without_drive == *p || without_drive.starts_with(&format!("{p}/")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safety::{SafetyDecision, SafetyEngine, SafetyMode, ToolAction};

    #[test]
    fn backslash_and_mixed_case_sensitive_paths_blocked_cross_platform() {
        let ws = std::env::temp_dir().join(format!(
            "ota_classifier_backslash_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&ws);

        for rel in [
            r".GIT\HOOKS\pre-commit",
            r".gIt\CoNfIg",
            r".Env",
            r".ENV.LOCAL",
            r".SsH\authorized_keys",
            r"nested\..\..\outside\pwn.txt",
            ".GIT/HOOKS/pre-commit",
            ".gIt/CoNfIg",
            ".SsH/authorized_keys",
            "nested/../../outside/pwn.txt",
        ] {
            let res = check_workspace_write_path(Path::new(rel), &ws);
            assert!(
                !res.is_safe_in_workspace(),
                "expected non-safe containment for `{rel}`, got {res:?}"
            );
        }

        let cls = classify_command(
            r#"Set-Content -Path .git\hooks\pre-commit -Value "evil""#,
            &ws,
        );
        assert_eq!(cls.tier, RiskTier::Escalate);

        let decision = SafetyEngine::default().evaluate(
            SafetyMode::Review,
            &ToolAction::RunCommand {
                command: r#"Set-Content -Path .git\hooks\pre-commit -Value "evil""#.to_string(),
                cwd: ws.clone(),
            },
        );
        match decision {
            SafetyDecision::NeedsApproval { risk, .. } => {
                assert_eq!(risk, RiskTier::Escalate);
            }
            other => panic!("expected NeedsApproval(Escalate), got {other:?}"),
        }

        for ext_win in [
            r"C:\Windows\System32\drivers\etc\hosts",
            r"D:\custom\outside.txt",
            r"\\fileserver\share\secret.txt",
        ] {
            let norm = normalize_backslash_to_forward_slash(Path::new(ext_win));
            assert!(is_windows_drive_or_unc(&norm), "expected external win path: {ext_win}");
            let res = check_workspace_write_path(Path::new(ext_win), &ws);
            assert!(
                matches!(res, PathContainment::OutsideWorkspace { .. }),
                "expected OutsideWorkspace for `{ext_win}`, got {res:?}"
            );
        }

        let _ = std::fs::remove_dir_all(&ws);
    }
}
