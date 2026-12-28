use std::path::{Path, PathBuf};

use anyhow::bail;
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use crate::exec::runner::CommandRunner;
use crate::exec::{
    CommandOutput, CommandRequest, DEFAULT_TIMEOUT_SECS, MAX_TIMEOUT_SECS, MIN_TIMEOUT_SECS,
};

/// Arguments for the `run_command` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunCommandArgs {
    pub command: String,
    #[serde(default)]
    pub cwd: Option<String>,
    #[serde(default)]
    pub timeout_secs: Option<u64>,
    #[serde(default)]
    pub background: bool,
}

/// Structured result of running `run_command` through [`CommandRunner`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandToolResult {
    pub resolved_cwd: PathBuf,
    pub output: CommandOutput,
    pub formatted_output: String,
}

/// Resolve the target working directory for `run_command`.
pub fn resolve_command_cwd(arg_cwd: Option<&str>, default_cwd: &Path) -> PathBuf {
    match arg_cwd.map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => {
            let p = Path::new(raw);
            if p.is_absolute() || default_cwd.as_os_str().is_empty() {
                p.to_path_buf()
            } else {
                default_cwd.join(p)
            }
        }
        None => default_cwd.to_path_buf(),
    }
}

/// Execute `run_command` via [`CommandRunner`], clamping `timeout_secs` to `[1, 300]`
/// (default `30`) and forwarding `cancel`.
pub async fn execute_run_command(
    runner: &CommandRunner,
    args: &RunCommandArgs,
    default_cwd: &Path,
    cancel: CancellationToken,
) -> anyhow::Result<CommandToolResult> {
    let command = args.command.trim();
    if command.is_empty() {
        bail!("run_command 'command' cannot be empty");
    }

    let resolved_cwd = resolve_command_cwd(args.cwd.as_deref(), default_cwd);
    let timeout_secs = args
        .timeout_secs
        .unwrap_or(DEFAULT_TIMEOUT_SECS)
        .clamp(MIN_TIMEOUT_SECS, MAX_TIMEOUT_SECS);

    let req = CommandRequest::new(args.command.clone(), resolved_cwd.clone())
        .with_timeout_secs(timeout_secs);

    // `run_process_tree_windows` holds raw Win32 FFI structs across `.await` boundaries,
    // making its Future `!Send`. Running `CommandRunner::run` inside a `spawn_blocking`
    // single-thread Tokio runtime keeps `execute_run_command` and `AgentRunner::run_turn` `Send`
    // while preserving `CancellationToken` responsiveness and tree termination.
    let runner_owned = runner.clone();
    let output = tokio::task::spawn_blocking(move || -> anyhow::Result<CommandOutput> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        rt.block_on(runner_owned.run(&req, cancel))
    })
    .await
    .map_err(|e| anyhow::anyhow!("command runner blocking task panicked: {e}"))??;
    let formatted_output = format_command_output(&output, &resolved_cwd);

    Ok(CommandToolResult {
        resolved_cwd,
        output,
        formatted_output,
    })
}

/// Format [`CommandOutput`] into a compact deterministic response for the 9B model.
pub fn format_command_output(output: &CommandOutput, cwd: &Path) -> String {
    let exit_str = match output.exit_code {
        Some(code) => code.to_string(),
        None => "none".to_string(),
    };
    let mut parts = vec![format!(
        "exit_code: {} | timed_out: {} | cancelled: {} | duration_ms: {} | cwd: {}",
        exit_str,
        output.timed_out,
        output.cancelled,
        output.duration_ms,
        cwd.display()
    )];

    if !output.stdout.is_empty() {
        parts.push(format!("--- stdout ---\n{}", output.stdout));
    } else {
        parts.push("--- stdout ---\n(empty)".to_string());
    }

    if !output.stderr.is_empty() {
        parts.push(format!("--- stderr ---\n{}", output.stderr));
    }

    parts.join("\n")
}
