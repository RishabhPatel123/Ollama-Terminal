use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use crate::exec::jobs::{
    JobManager, DEFAULT_JOB_TAIL_LINES, DEFAULT_JOB_WAIT_SECS, MAX_JOB_TAIL_LINES,
    MAX_JOB_WAIT_SECS,
};

/// Action supported by `manage_job`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ManageJobAction {
    List,
    Status,
    Tail,
    Wait,
    Stop,
}

impl ManageJobAction {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::List => "list",
            Self::Status => "status",
            Self::Tail => "tail",
            Self::Wait => "wait",
            Self::Stop => "stop",
        }
    }

    pub const fn is_read_only(self) -> bool {
        !matches!(self, Self::Stop)
    }
}

/// Arguments for the `manage_job` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManageJobArgs {
    pub action: ManageJobAction,
    #[serde(default)]
    pub job_id: Option<String>,
    #[serde(default)]
    pub wait_secs: Option<u64>,
    #[serde(default)]
    pub tail_lines: Option<usize>,
}

/// Execute `manage_job` against [`JobManager`].
pub async fn execute_manage_job(
    jobs: &JobManager,
    args: &ManageJobArgs,
    cancel: CancellationToken,
) -> anyhow::Result<String> {
    let tail_lines = args
        .tail_lines
        .unwrap_or(DEFAULT_JOB_TAIL_LINES)
        .clamp(1, MAX_JOB_TAIL_LINES);

    match args.action {
        ManageJobAction::List => {
            let list = jobs.list(tail_lines);
            if list.is_empty() {
                return Ok("No background jobs have been started yet.".to_string());
            }
            let lines: Vec<String> = list
                .into_iter()
                .map(|j| {
                    let st = match j.status {
                        crate::exec::JobStatus::Running => "running".to_string(),
                        crate::exec::JobStatus::Exited(Some(c)) => format!("exited({c})"),
                        crate::exec::JobStatus::Exited(None) => "exited".to_string(),
                        crate::exec::JobStatus::Stopped => "stopped".to_string(),
                    };
                    format!(
                        "- {} [{}] ({}ms): {}",
                        j.id, st, j.elapsed_ms, j.command
                    )
                })
                .collect();
            Ok(format!("Background jobs:\n{}", lines.join("\n")))
        }
        ManageJobAction::Status | ManageJobAction::Tail => {
            let job_id = args
                .job_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("'job_id' is required for status/tail"))?;
            Ok(jobs.status(job_id, tail_lines)?.format_summary())
        }
        ManageJobAction::Wait => {
            let job_id = args
                .job_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("'job_id' is required for wait"))?;
            let wait_secs = args
                .wait_secs
                .unwrap_or(DEFAULT_JOB_WAIT_SECS)
                .clamp(1, MAX_JOB_WAIT_SECS);
            Ok(jobs
                .wait(job_id, wait_secs, tail_lines, cancel)
                .await?
                .format_summary())
        }
        ManageJobAction::Stop => {
            let job_id = args
                .job_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| anyhow::anyhow!("'job_id' is required for stop"))?;
            Ok(jobs.stop(job_id)?.format_summary())
        }
    }
}
