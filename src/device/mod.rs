pub mod render;

use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::redaction;

pub use render::render_device_context;

/// Maximum number of workspace directory entries included when `include_dir_listing` is enabled.
pub const MAX_DIR_LISTING_ENTRIES: usize = 30;

/// Maximum byte length of a single directory entry name in `workspace_snippets`.
const MAX_DIR_ENTRY_CHARS: usize = 256;

/// Maximum stdout bytes read from `git status --porcelain=v1 -b`.
const MAX_GIT_STATUS_BYTES: usize = 256 * 1024;

/// Timeout for bounded `git status` execution.
const GIT_STATUS_TIMEOUT: Duration = Duration::from_millis(1500);

/// Kind of bounded workspace snippet attached to [`DeviceContext`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorkspaceSnippetKind {
    DirListing,
    GitSummary,
}

/// Optional bounded workspace context snippet (directory listing or git summary).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkspaceSnippet {
    pub kind: WorkspaceSnippetKind,
    pub title: String,
    pub content: String,
}

/// Inspectable device context collected locally without dumping raw environment variables.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceContext {
    pub os: String,
    pub distro: String,
    pub os_version: String,
    pub arch: String,
    pub hostname: String,
    pub shell: String,
    pub cwd: String,
    pub is_elevated: bool,
    pub workspace_snippets: Vec<WorkspaceSnippet>,
}

/// Toggleable slices controlling which device details are collected and injected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct DeviceSliceConfig {
    pub include_os_arch: bool,
    pub include_hostname: bool,
    pub include_shell_cwd: bool,
    pub include_elevation: bool,
    pub include_dir_listing: bool,
    pub include_git_summary: bool,
}

impl Default for DeviceSliceConfig {
    fn default() -> Self {
        Self {
            include_os_arch: true,
            include_hostname: true,
            include_shell_cwd: true,
            include_elevation: true,
            include_dir_listing: false,
            include_git_summary: false,
        }
    }
}

/// Collect local device metadata and optional bounded workspace snippets for `cwd`.
///
/// Hard rule: NEVER iterates or dumps `std::env::vars()`.
pub fn collect(cwd: &Path, slices: &DeviceSliceConfig) -> DeviceContext {
    let os = detect_os();
    let arch = std::env::consts::ARCH.to_string();
    let (distro, os_version) = detect_distro_and_version();
    let hostname = detect_hostname();
    let shell = detect_shell();
    let resolved_cwd = resolve_cwd_string(cwd);
    let is_elevated = detect_is_elevated();

    let mut workspace_snippets = Vec::new();
    if slices.include_dir_listing {
        if let Some(snippet) = collect_dir_listing(cwd) {
            workspace_snippets.push(snippet);
        }
    }
    if slices.include_git_summary {
        if let Some(snippet) = collect_git_summary(cwd) {
            workspace_snippets.push(snippet);
        }
    }

    DeviceContext {
        os,
        distro,
        os_version,
        arch,
        hostname,
        shell,
        cwd: resolved_cwd,
        is_elevated,
        workspace_snippets,
    }
}

fn detect_os() -> String {
    #[cfg(target_os = "windows")]
    {
        "windows".to_string()
    }
    #[cfg(target_os = "linux")]
    {
        "linux".to_string()
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        std::env::consts::OS.to_string()
    }
}

fn detect_hostname() -> String {
    match hostname::get() {
        Ok(name) => {
            let trimmed = name.to_string_lossy().trim().to_string();
            if trimmed.is_empty() {
                "unknown".to_string()
            } else {
                redaction::scrub(&trimmed)
            }
        }
        Err(_) => "unknown".to_string(),
    }
}

fn resolve_cwd_string(cwd: &Path) -> String {
    if !cwd.as_os_str().is_empty() {
        cwd.to_string_lossy().into_owned()
    } else {
        std::env::current_dir()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| ".".to_string())
    }
}

fn detect_shell() -> String {
    #[cfg(windows)]
    {
        if has_executable_on_path("pwsh.exe") {
            "pwsh".to_string()
        } else {
            "powershell".to_string()
        }
    }
    #[cfg(unix)]
    {
        if let Some(shell_var) = std::env::var_os("SHELL") {
            if let Some(name) = extract_shell_basename(&shell_var.to_string_lossy()) {
                return name;
            }
        }
        if Path::new("/bin/bash").exists() || Path::new("/usr/bin/bash").exists() {
            "bash".to_string()
        } else {
            "sh".to_string()
        }
    }
    #[cfg(not(any(windows, unix)))]
    {
        "sh".to_string()
    }
}

#[cfg(windows)]
fn has_executable_on_path(exe_name: &str) -> bool {
    if let Some(path_os) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_os) {
            if dir.join(exe_name).is_file() {
                return true;
            }
        }
    }
    false
}

#[cfg_attr(windows, allow(dead_code))]
fn extract_shell_basename(raw_shell: &str) -> Option<String> {
    let trimmed = raw_shell.trim();
    if trimmed.is_empty() {
        return None;
    }
    let base = trimmed
        .rsplit(['/', '\\'])
        .next()
        .map(str::trim)
        .unwrap_or("");
    if base.is_empty() {
        None
    } else {
        Some(base.to_string())
    }
}

#[cfg(windows)]
fn detect_is_elevated() -> bool {
    use std::mem::size_of;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::Security::{
        GetTokenInformation, TokenElevation, TOKEN_ELEVATION, TOKEN_QUERY,
    };
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};

    let mut token: HANDLE = std::ptr::null_mut();
    // SAFETY: `GetCurrentProcess()` returns a pseudo-handle; `token` is a valid out pointer.
    let opened = unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) };
    if opened == 0 || token.is_null() {
        return false;
    }

    let mut elevation = TOKEN_ELEVATION { TokenIsElevated: 0 };
    let mut returned_len: u32 = 0;
    // SAFETY: `token` is an open TOKEN_QUERY handle and `elevation` matches `TokenElevation`.
    let ok = unsafe {
        GetTokenInformation(
            token,
            TokenElevation,
            (&mut elevation as *mut TOKEN_ELEVATION).cast(),
            size_of::<TOKEN_ELEVATION>() as u32,
            &mut returned_len,
        )
    };
    // SAFETY: `token` was opened by `OpenProcessToken` and must be closed once.
    unsafe {
        CloseHandle(token);
    }

    ok != 0 && elevation.TokenIsElevated != 0
}

#[cfg(unix)]
fn detect_is_elevated() -> bool {
    // SAFETY: `geteuid()` is always safe to call and has no preconditions.
    unsafe { libc::geteuid() == 0 }
}

#[cfg(not(any(windows, unix)))]
fn detect_is_elevated() -> bool {
    false
}

#[cfg(windows)]
fn detect_distro_and_version() -> (String, String) {
    let ver = query_windows_version_info();
    let reg = query_windows_registry_info();

    let build = ver
        .as_ref()
        .map(|(.., b)| *b)
        .or_else(|| reg.current_build.as_deref().and_then(|s| s.parse::<u32>().ok()));

    let mut product = reg
        .product_name
        .unwrap_or_else(|| "Windows".to_string());
    if let Some(b) = build {
        // Microsoft registry `ProductName` commonly remains "Windows 10 ..." on Windows 11 builds (>= 22000).
        if b >= 22000 && product.starts_with("Windows 10") {
            product = product.replacen("Windows 10", "Windows 11", 1);
        }
    }

    let distro = match reg.display_version {
        Some(dv) if !dv.is_empty() && !product.contains(&dv) => format!("{product} {dv}"),
        _ => product,
    };

    let os_version = match (ver, reg.ubr) {
        (Some((maj, min, bld)), Some(ubr)) => format!("{maj}.{min}.{bld}.{ubr}"),
        (Some((maj, min, bld)), None) => format!("{maj}.{min}.{bld}"),
        (None, _) => reg
            .current_build
            .unwrap_or_else(|| "unknown".to_string()),
    };

    (distro, os_version)
}

#[cfg(windows)]
fn query_windows_version_info() -> Option<(u32, u32, u32)> {
    use windows_sys::Win32::System::SystemInformation::{GetVersionExW, OSVERSIONINFOW};

    #[link(name = "ntdll")]
    extern "system" {
        fn RtlGetVersion(lp_version_information: *mut OSVERSIONINFOW) -> i32;
    }

    // SAFETY: `OSVERSIONINFOW` is a plain-old-data C struct initialized with its exact byte size.
    let mut info: OSVERSIONINFOW = unsafe { std::mem::zeroed() };
    info.dwOSVersionInfoSize = std::mem::size_of::<OSVERSIONINFOW>() as u32;

    // SAFETY: `info` has `dwOSVersionInfoSize` set to `size_of::<OSVERSIONINFOW>()`.
    let status = unsafe { RtlGetVersion(&mut info) };
    if status == 0 && info.dwMajorVersion > 0 {
        return Some((info.dwMajorVersion, info.dwMinorVersion, info.dwBuildNumber));
    }

    // SAFETY: fallback to `GetVersionExW` with initialized `dwOSVersionInfoSize`.
    let ok = unsafe { GetVersionExW(&mut info) };
    if ok != 0 && info.dwMajorVersion > 0 {
        Some((info.dwMajorVersion, info.dwMinorVersion, info.dwBuildNumber))
    } else {
        None
    }
}

#[cfg(windows)]
struct WindowsRegistryInfo {
    product_name: Option<String>,
    display_version: Option<String>,
    current_build: Option<String>,
    ubr: Option<u32>,
}

#[cfg(windows)]
fn query_windows_registry_info() -> WindowsRegistryInfo {
    use windows_sys::Win32::Foundation::{ERROR_MORE_DATA, ERROR_SUCCESS};
    use windows_sys::Win32::System::Registry::{
        RegCloseKey, RegOpenKeyExW, RegQueryValueExW, HKEY, HKEY_LOCAL_MACHINE, KEY_READ,
        REG_DWORD, REG_SZ,
    };

    fn to_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn read_reg_sz(hkey: HKEY, name: &str) -> Option<String> {
        let wide_name = to_wide(name);
        let mut reg_type: u32 = 0;
        let mut buf: Vec<u16> = vec![0; 128];
        let mut cb_data: u32 = (buf.len() * std::mem::size_of::<u16>()) as u32;

        // SAFETY: `hkey` is an open registry key, `wide_name` is null-terminated, and `buf` holds `cb_data` bytes.
        let mut status = unsafe {
            RegQueryValueExW(
                hkey,
                wide_name.as_ptr(),
                std::ptr::null(),
                &mut reg_type,
                buf.as_mut_ptr().cast(),
                &mut cb_data,
            )
        };

        if status == ERROR_MORE_DATA {
            let needed_u16 = (cb_data as usize).div_ceil(std::mem::size_of::<u16>());
            buf.resize(needed_u16, 0);
            cb_data = (buf.len() * std::mem::size_of::<u16>()) as u32;
            // SAFETY: `buf` has been resized to `cb_data` bytes.
            status = unsafe {
                RegQueryValueExW(
                    hkey,
                    wide_name.as_ptr(),
                    std::ptr::null(),
                    &mut reg_type,
                    buf.as_mut_ptr().cast(),
                    &mut cb_data,
                )
            };
        }

        if status != ERROR_SUCCESS || reg_type != REG_SZ {
            return None;
        }

        let u16_len = (cb_data as usize) / std::mem::size_of::<u16>();
        let slice = &buf[..u16_len.min(buf.len())];
        let trimmed_len = slice.iter().position(|&c| c == 0).unwrap_or(slice.len());
        let value = String::from_utf16_lossy(&slice[..trimmed_len])
            .trim()
            .to_string();
        if value.is_empty() {
            None
        } else {
            Some(value)
        }
    }

    fn read_reg_dword(hkey: HKEY, name: &str) -> Option<u32> {
        let wide_name = to_wide(name);
        let mut reg_type: u32 = 0;
        let mut val: u32 = 0;
        let mut cb_data: u32 = std::mem::size_of::<u32>() as u32;

        // SAFETY: `hkey` is open and `val` is a 4-byte `u32` matching `cb_data`.
        let status = unsafe {
            RegQueryValueExW(
                hkey,
                wide_name.as_ptr(),
                std::ptr::null(),
                &mut reg_type,
                (&mut val as *mut u32).cast(),
                &mut cb_data,
            )
        };
        if status == ERROR_SUCCESS && reg_type == REG_DWORD {
            Some(val)
        } else {
            None
        }
    }

    let subkey = to_wide(r"SOFTWARE\Microsoft\Windows NT\CurrentVersion");
    let mut hkey: HKEY = std::ptr::null_mut();
    // SAFETY: `subkey` is null-terminated and `hkey` is a valid out pointer.
    let status = unsafe {
        RegOpenKeyExW(
            HKEY_LOCAL_MACHINE,
            subkey.as_ptr(),
            0,
            KEY_READ,
            &mut hkey,
        )
    };
    if status != ERROR_SUCCESS || hkey.is_null() {
        return WindowsRegistryInfo {
            product_name: None,
            display_version: None,
            current_build: None,
            ubr: None,
        };
    }

    let info = WindowsRegistryInfo {
        product_name: read_reg_sz(hkey, "ProductName"),
        display_version: read_reg_sz(hkey, "DisplayVersion"),
        current_build: read_reg_sz(hkey, "CurrentBuild"),
        ubr: read_reg_dword(hkey, "UBR"),
    };

    // SAFETY: `hkey` was successfully opened by `RegOpenKeyExW`.
    unsafe {
        RegCloseKey(hkey);
    }

    info
}

#[cfg(unix)]
fn detect_distro_and_version() -> (String, String) {
    let distro = std::fs::read_to_string("/etc/os-release")
        .or_else(|_| std::fs::read_to_string("/usr/lib/os-release"))
        .ok()
        .and_then(|raw| parse_os_release_pretty_name(&raw))
        .unwrap_or_else(|| "Linux".to_string());

    let os_version = detect_unix_uname_release();
    (distro, os_version)
}

#[cfg(unix)]
fn detect_unix_uname_release() -> String {
    // SAFETY: `utsname` is a plain C struct zero-initialized before passing to `libc::uname`.
    let mut uts: libc::utsname = unsafe { std::mem::zeroed() };
    // SAFETY: `uts` points to a valid `libc::utsname` buffer.
    if unsafe { libc::uname(&mut uts) } == 0 {
        // SAFETY: `uname` null-terminates `uts.release` within the fixed array.
        let c_str = unsafe { std::ffi::CStr::from_ptr(uts.release.as_ptr()) };
        let rel = c_str.to_string_lossy().trim().to_string();
        if !rel.is_empty() {
            return rel;
        }
    }
    "unknown".to_string()
}

#[cfg(not(any(windows, unix)))]
fn detect_distro_and_version() -> (String, String) {
    (std::env::consts::OS.to_string(), "unknown".to_string())
}

#[cfg_attr(windows, allow(dead_code))]
fn parse_os_release_pretty_name(content: &str) -> Option<String> {
    let mut name_fallback: Option<String> = None;
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(val) = trimmed.strip_prefix("PRETTY_NAME=") {
            let unquoted = unquote_os_release_value(val);
            if !unquoted.is_empty() {
                return Some(unquoted);
            }
        } else if name_fallback.is_none() {
            if let Some(val) = trimmed.strip_prefix("NAME=") {
                let unquoted = unquote_os_release_value(val);
                if !unquoted.is_empty() {
                    name_fallback = Some(unquoted);
                }
            }
        }
    }
    name_fallback
}

#[cfg_attr(windows, allow(dead_code))]
fn unquote_os_release_value(raw: &str) -> String {
    let trimmed = raw.trim();
    if (trimmed.starts_with('"') && trimmed.ends_with('"') && trimmed.len() >= 2)
        || (trimmed.starts_with('\'') && trimmed.ends_with('\'') && trimmed.len() >= 2)
    {
        trimmed[1..trimmed.len() - 1]
            .replace(r#"\""#, "\"")
            .replace(r"\\", "\\")
            .trim()
            .to_string()
    } else {
        trimmed.to_string()
    }
}

fn collect_dir_listing(cwd: &Path) -> Option<WorkspaceSnippet> {
    let read_dir = match std::fs::read_dir(cwd) {
        Ok(rd) => rd,
        Err(_) => return None,
    };

    let mut entries: Vec<String> = Vec::new();
    for item in read_dir.flatten() {
        let raw_name = item.file_name().to_string_lossy().into_owned();
        if raw_name.is_empty() {
            continue;
        }
        let is_dir = item.file_type().map(|ft| ft.is_dir()).unwrap_or(false);
        let bounded_name = truncate_chars(&raw_name, MAX_DIR_ENTRY_CHARS);
        if is_dir {
            entries.push(format!("{bounded_name}/"));
        } else {
            entries.push(bounded_name);
        }
    }

    entries.sort();
    let total_count = entries.len();
    entries.truncate(MAX_DIR_LISTING_ENTRIES);

    let title = if total_count > MAX_DIR_LISTING_ENTRIES {
        format!(
            "dir_listing (showing {} of {} entries, max {}):",
            entries.len(),
            total_count,
            MAX_DIR_LISTING_ENTRIES
        )
    } else {
        format!("dir_listing ({} entries):", entries.len())
    };

    let content = if entries.is_empty() {
        "(empty)".to_string()
    } else {
        entries.join("\n")
    };

    Some(WorkspaceSnippet {
        kind: WorkspaceSnippetKind::DirListing,
        title,
        content,
    })
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(3)).collect();
        out.push_str("...");
        out
    }
}

fn has_git_ancestor(cwd: &Path) -> bool {
    cwd.ancestors().any(|dir| dir.join(".git").exists())
}

fn collect_git_summary(cwd: &Path) -> Option<WorkspaceSnippet> {
    if !has_git_ancestor(cwd) {
        return None;
    }

    let output = run_bounded_git_status(cwd, GIT_STATUS_TIMEOUT)?;
    let (branch, dirty_count) = parse_git_status_porcelain(&output)?;
    Some(WorkspaceSnippet {
        kind: WorkspaceSnippetKind::GitSummary,
        title: "git_summary:".to_string(),
        content: format!("branch: {branch} | dirty: {dirty_count}"),
    })
}

fn run_bounded_git_status(cwd: &Path, timeout: Duration) -> Option<String> {
    let mut cmd = Command::new("git");
    cmd.arg("-C")
        .arg(cwd)
        .args(["status", "--porcelain=v1", "-b"])
        .env("GIT_OPTIONAL_LOCKS", "0")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());

    let mut child = cmd.spawn().ok()?;
    let mut stdout = child.stdout.take()?;

    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut buf = Vec::with_capacity(1024);
        let mut limited = (&mut stdout).take(MAX_GIT_STATUS_BYTES as u64);
        let _ = limited.read_to_end(&mut buf);
        let _ = tx.send(buf);
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    };

    if !status.success() {
        return None;
    }

    let remaining = deadline.saturating_duration_since(Instant::now());
    let bytes = rx
        .recv_timeout(remaining.max(Duration::from_millis(100)))
        .ok()?;
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

fn parse_git_status_porcelain(output: &str) -> Option<(String, usize)> {
    let mut lines = output.lines().filter(|l| !l.trim().is_empty());
    let header = lines.next()?;
    let branch = if let Some(rest) = header.strip_prefix("## ") {
        if let Some(b) = rest.strip_prefix("No commits yet on ") {
            b.trim().to_string()
        } else if let Some(b) = rest.strip_prefix("Initial commit on ") {
            b.trim().to_string()
        } else if rest.starts_with("HEAD (no branch)") {
            "HEAD (detached)".to_string()
        } else if let Some((local, _)) = rest.split_once("...") {
            local.trim().to_string()
        } else if let Some((local, _)) = rest.split_once(" [") {
            local.trim().to_string()
        } else {
            rest.trim().to_string()
        }
    } else {
        return None;
    };

    let dirty_count = lines.count();
    Some((branch, dirty_count))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_slice_config_matches_spec() {
        let cfg = DeviceSliceConfig::default();
        assert!(cfg.include_os_arch);
        assert!(cfg.include_hostname);
        assert!(cfg.include_shell_cwd);
        assert!(cfg.include_elevation);
        assert!(!cfg.include_dir_listing);
        assert!(!cfg.include_git_summary);

        let from_empty_json: DeviceSliceConfig =
            serde_json::from_str("{}").expect("deserialize empty json with defaults");
        assert_eq!(from_empty_json, cfg);
    }

    #[test]
    fn parses_linux_os_release_pretty_name() {
        let sample = r#"
NAME="Ubuntu"
VERSION="22.04.4 LTS (Jammy Jellyfish)"
ID=ubuntu
PRETTY_NAME="Ubuntu 22.04.4 LTS"
"#;
        assert_eq!(
            parse_os_release_pretty_name(sample).as_deref(),
            Some("Ubuntu 22.04.4 LTS")
        );
    }

    #[test]
    fn extracts_unix_shell_basename_without_dumping_env() {
        assert_eq!(extract_shell_basename("/bin/bash").as_deref(), Some("bash"));
        assert_eq!(
            extract_shell_basename("/usr/bin/zsh").as_deref(),
            Some("zsh")
        );
        assert_eq!(extract_shell_basename("  ").as_deref(), None);
    }

    #[test]
    fn parses_git_porcelain_branch_and_dirty_count() {
        let porcelain = "## main...origin/main [ahead 1]\n M src/lib.rs\n?? temp.txt\n";
        assert_eq!(
            parse_git_status_porcelain(porcelain),
            Some(("main".to_string(), 2))
        );

        let clean = "## No commits yet on feature/m3\n";
        assert_eq!(
            parse_git_status_porcelain(clean),
            Some(("feature/m3".to_string(), 0))
        );

        let detached = "## HEAD (no branch)\nA  staged.rs\n";
        assert_eq!(
            parse_git_status_porcelain(detached),
            Some(("HEAD (detached)".to_string(), 1))
        );
    }
}
