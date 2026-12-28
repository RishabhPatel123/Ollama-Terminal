use std::path::Path;
use std::time::Duration;

use anyhow::Context;
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use tokio_util::sync::CancellationToken;

use crate::exec::process_tree::run_process_tree;
use crate::exec::{
    strip_ansi, truncate_bounded, CommandOutput, CommandRequest, ShellKind, MAX_TIMEOUT_SECS,
    MIN_TIMEOUT_SECS,
};

/// Forced non-interactive environment variables applied to every runner invocation (SPEC §7.1).
pub const FORCED_NON_INTERACTIVE_ENV: &[(&str, &str)] = &[
    ("PAGER", "cat"),
    ("GIT_PAGER", "cat"),
    ("MANPAGER", "cat"),
    ("TERM", "dumb"),
    ("NO_COLOR", "1"),
    ("CI", "true"),
    ("DEBIAN_FRONTEND", "noninteractive"),
    ("PIP_NO_INPUT", "1"),
];

/// Structured non-interactive command runner (Channel A).
#[derive(Debug, Clone, Default)]
pub struct CommandRunner;

impl CommandRunner {
    pub fn new() -> Self {
        Self
    }

    /// Execute `req` inside an isolated process tree with bounded timeout and cancellation.
    pub async fn run(
        &self,
        req: &CommandRequest,
        cancel: CancellationToken,
    ) -> anyhow::Result<CommandOutput> {
        let cwd = resolve_cwd(&req.cwd)?;
        let timeout_secs = req.timeout_secs.clamp(MIN_TIMEOUT_SECS, MAX_TIMEOUT_SECS);
        let timeout = Duration::from_secs(timeout_secs);

        let (program, args) = build_shell_invocation(&req.command, req.shell);

        let raw = run_process_tree(
            &program,
            &args,
            &cwd,
            FORCED_NON_INTERACTIVE_ENV,
            timeout,
            cancel,
        )
        .await?;

        let raw_stdout = String::from_utf8_lossy(&raw.stdout_bytes);
        let raw_stderr = String::from_utf8_lossy(&raw.stderr_bytes);

        let clean_stdout = strip_ansi(&raw_stdout);
        let clean_stderr = strip_ansi(&raw_stderr);

        let (stdout, stdout_truncated_bytes) = truncate_bounded(&clean_stdout, &req.truncation);
        let (stderr, stderr_truncated_bytes) = truncate_bounded(&clean_stderr, &req.truncation);

        Ok(CommandOutput {
            exit_code: raw.exit_code,
            timed_out: raw.timed_out,
            cancelled: raw.cancelled,
            duration_ms: raw.duration_ms,
            stdout,
            stderr,
            stdout_truncated_bytes,
            stderr_truncated_bytes,
        })
    }
}

fn resolve_cwd(cwd: &Path) -> anyhow::Result<std::path::PathBuf> {
    if cwd.as_os_str().is_empty() {
        return std::env::current_dir().context("failed to determine current working directory");
    }
    if !cwd.exists() {
        anyhow::bail!("working directory does not exist: '{}'", cwd.display());
    }
    if !cwd.is_dir() {
        anyhow::bail!(
            "working directory path is not a directory: '{}'",
            cwd.display()
        );
    }
    Ok(cwd.to_path_buf())
}

/// Build the wrapped PowerShell UTF-16LE `-EncodedCommand` payload per SPEC §7.1.
pub fn encode_powershell_command(user_command: &str) -> String {
    let script = format!(
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8\n\
         $OutputEncoding = [System.Text.Encoding]::UTF8\n\
         $ErrorActionPreference = 'Continue'\n\
         {user_command}\n\
         if ($null -ne $LASTEXITCODE -and $LASTEXITCODE -ne 0) {{ exit $LASTEXITCODE }}\n\
         elseif (-not $?) {{ exit 1 }}\n\
         else {{ exit 0 }}"
    );

    let mut utf16le_bytes = Vec::with_capacity(script.len() * 2);
    for unit in script.encode_utf16() {
        utf16le_bytes.extend_from_slice(&unit.to_le_bytes());
    }
    BASE64.encode(&utf16le_bytes)
}

pub(crate) fn build_shell_invocation(command: &str, shell: ShellKind) -> (String, Vec<String>) {
    match shell {
        ShellKind::PowerShell => powershell_invocation("powershell.exe", command),
        ShellKind::Pwsh => {
            #[cfg(windows)]
            {
                powershell_invocation("pwsh.exe", command)
            }
            #[cfg(not(windows))]
            {
                powershell_invocation("pwsh", command)
            }
        }
        ShellKind::Bash => unix_shell_invocation("/bin/bash", command),
        ShellKind::Sh => unix_shell_invocation("/bin/sh", command),
        ShellKind::Auto => {
            #[cfg(windows)]
            {
                powershell_invocation("powershell.exe", command)
            }
            #[cfg(not(windows))]
            {
                if Path::new("/bin/bash").exists() {
                    unix_shell_invocation("/bin/bash", command)
                } else {
                    unix_shell_invocation("/bin/sh", command)
                }
            }
        }
    }
}

fn powershell_invocation(exe: &str, command: &str) -> (String, Vec<String>) {
    let encoded = encode_powershell_command(command);
    (
        exe.to_string(),
        vec![
            "-NoLogo".to_string(),
            "-NoProfile".to_string(),
            "-NonInteractive".to_string(),
            "-OutputFormat".to_string(),
            "Text".to_string(),
            "-ExecutionPolicy".to_string(),
            "Bypass".to_string(),
            "-EncodedCommand".to_string(),
            encoded,
        ],
    )
}

fn unix_shell_invocation(shell_path: &str, command: &str) -> (String, Vec<String>) {
    // Non-login `-c` avoids MOTD/profile output polluting structured stdout.
    (
        shell_path.to_string(),
        vec!["-c".to_string(), command.to_string()],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_powershell_command_roundtrips_utf16le_with_quotes_and_utf8() {
        let cmd = r#"Write-Output "hello 'world' ✓"; cmd /c "exit 7""#;
        let b64 = encode_powershell_command(cmd);
        let bytes = BASE64.decode(&b64).expect("valid base64");
        assert_eq!(bytes.len() % 2, 0);
        let units: Vec<u16> = bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let decoded = String::from_utf16(&units).expect("valid utf-16");
        assert!(decoded.contains(cmd));
        assert!(decoded.contains("$LASTEXITCODE"));
        assert!(decoded.contains("[Console]::OutputEncoding"));
    }

    #[test]
    fn non_login_bash_invocation_uses_dash_c() {
        let (prog, args) = unix_shell_invocation("/bin/bash", "echo hi");
        assert_eq!(prog, "/bin/bash");
        assert_eq!(args, vec!["-c", "echo hi"]);
    }
}
