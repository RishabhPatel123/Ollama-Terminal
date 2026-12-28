use std::collections::{HashMap, VecDeque};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Context;
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

use crate::exec::runner::{build_shell_invocation, FORCED_NON_INTERACTIVE_ENV};
use crate::exec::{strip_ansi, truncate_bounded, ShellKind, TruncationPolicy};

/// Maximum raw bytes retained in memory per background job stream (256 KiB).
const MAX_JOB_STREAM_BYTES: usize = 256 * 1024;
pub const DEFAULT_JOB_WAIT_SECS: u64 = 10;
pub const MAX_JOB_WAIT_SECS: u64 = 60;
pub const DEFAULT_JOB_TAIL_LINES: usize = 60;
pub const MAX_JOB_TAIL_LINES: usize = 150;

/// Lifecycle state of a managed background job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobStatus {
    Running,
    Exited(Option<i32>),
    Stopped,
}

impl JobStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Exited(_) => "exited",
            Self::Stopped => "stopped",
        }
    }
}

/// Point-in-time snapshot of a managed background job.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JobSnapshot {
    pub id: String,
    pub command: String,
    pub cwd: PathBuf,
    pub status: JobStatus,
    pub elapsed_ms: u64,
    pub stdout_tail: String,
    pub stderr_tail: String,
    pub stdout_total_bytes: usize,
    pub stderr_total_bytes: usize,
}

impl JobSnapshot {
    pub fn format_summary(&self) -> String {
        let exit_str = match self.status {
            JobStatus::Running => "running".to_string(),
            JobStatus::Exited(Some(c)) => format!("exited (code {c})"),
            JobStatus::Exited(None) => "exited (unknown code)".to_string(),
            JobStatus::Stopped => "stopped".to_string(),
        };
        let mut out = format!(
            "job_id: {} | status: {} | elapsed_ms: {} | cwd: {}\ncommand: {}",
            self.id,
            exit_str,
            self.elapsed_ms,
            self.cwd.display(),
            self.command
        );
        if !self.stdout_tail.is_empty() {
            out.push_str(&format!("\n--- stdout tail ---\n{}", self.stdout_tail));
        }
        if !self.stderr_tail.is_empty() {
            out.push_str(&format!("\n--- stderr tail ---\n{}", self.stderr_tail));
        }
        if self.stdout_tail.is_empty() && self.stderr_tail.is_empty() {
            out.push_str("\n(no output yet)");
        }
        out
    }
}

#[derive(Default)]
struct StreamRing {
    bytes: VecDeque<u8>,
    total_bytes: usize,
}

impl StreamRing {
    fn push(&mut self, slice: &[u8]) {
        self.total_bytes = self.total_bytes.saturating_add(slice.len());
        if slice.len() >= MAX_JOB_STREAM_BYTES {
            self.bytes.clear();
            let start = slice.len() - MAX_JOB_STREAM_BYTES;
            self.bytes.extend(&slice[start..]);
            return;
        }
        let overflow = (self.bytes.len() + slice.len()).saturating_sub(MAX_JOB_STREAM_BYTES);
        for _ in 0..overflow {
            self.bytes.pop_front();
        }
        self.bytes.extend(slice);
    }

    fn tail_text(&self, tail_lines: usize) -> String {
        let raw_vec: Vec<u8> = self.bytes.iter().copied().collect();
        let raw = String::from_utf8_lossy(&raw_vec);
        let clean = strip_ansi(&raw);
        let bounded_lines = tail_lines.clamp(1, MAX_JOB_TAIL_LINES);
        let lines: Vec<&str> = clean.lines().collect();
        let sliced = if lines.len() > bounded_lines {
            lines[lines.len() - bounded_lines..].join("\n")
        } else {
            clean
        };
        let (bounded, _) = truncate_bounded(&sliced, &TruncationPolicy::default());
        bounded
    }
}

#[cfg(windows)]
struct PlatformProcessKiller {
    job_handle: isize,
}

#[cfg(windows)]
impl PlatformProcessKiller {
    fn terminate(&self) {
        use windows_sys::Win32::Foundation::HANDLE;
        use windows_sys::Win32::System::JobObjects::TerminateJobObject;
        if self.job_handle != 0 {
            // SAFETY: `job_handle` is a valid Win32 Job Object handle owned by this killer.
            unsafe {
                TerminateJobObject(self.job_handle as HANDLE, 1);
            }
        }
    }
}

#[cfg(windows)]
impl Drop for PlatformProcessKiller {
    fn drop(&mut self) {
        use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
        if self.job_handle != 0 {
            // SAFETY: Closing Job Object handle with KILL_ON_JOB_CLOSE terminates descendants.
            unsafe {
                CloseHandle(self.job_handle as HANDLE);
            }
            self.job_handle = 0;
        }
    }
}

#[cfg(unix)]
struct PlatformProcessKiller {
    pgid: libc::pid_t,
}

#[cfg(unix)]
impl PlatformProcessKiller {
    fn terminate(&self) {
        if self.pgid > 0 {
            // SAFETY: `pgid` is a dedicated session/process-group leader from `setsid()`.
            unsafe {
                libc::killpg(self.pgid, libc::SIGKILL);
            }
        }
    }
}

#[cfg(unix)]
impl Drop for PlatformProcessKiller {
    fn drop(&mut self) {}
}

struct JobEntry {
    id: String,
    command: String,
    cwd: PathBuf,
    started_at: Instant,
    finished_at: Mutex<Option<Instant>>,
    status: Mutex<JobStatus>,
    stdout: Arc<Mutex<StreamRing>>,
    stderr: Arc<Mutex<StreamRing>>,
    killer: Mutex<Option<PlatformProcessKiller>>,
    done_notify: Arc<Notify>,
}

impl JobEntry {
    fn snapshot(&self, tail_lines: usize) -> JobSnapshot {
        let status = *self.status.lock().unwrap();
        let finished = *self.finished_at.lock().unwrap();
        let elapsed_ms = match finished {
            Some(end) => end.saturating_duration_since(self.started_at).as_millis() as u64,
            None => self.started_at.elapsed().as_millis() as u64,
        };
        let (stdout_tail, stdout_total_bytes) = {
            let guard = self.stdout.lock().unwrap();
            (guard.tail_text(tail_lines), guard.total_bytes)
        };
        let (stderr_tail, stderr_total_bytes) = {
            let guard = self.stderr.lock().unwrap();
            (guard.tail_text(tail_lines), guard.total_bytes)
        };
        JobSnapshot {
            id: self.id.clone(),
            command: self.command.clone(),
            cwd: self.cwd.clone(),
            status,
            elapsed_ms,
            stdout_tail,
            stderr_tail,
            stdout_total_bytes,
            stderr_total_bytes,
        }
    }

    fn stop(&self) {
        {
            let mut st = self.status.lock().unwrap();
            if *st == JobStatus::Running {
                *st = JobStatus::Stopped;
            }
        }
        {
            let mut fin = self.finished_at.lock().unwrap();
            if fin.is_none() {
                *fin = Some(Instant::now());
            }
        }
        if let Some(killer) = self.killer.lock().unwrap().take() {
            killer.terminate();
        }
        self.done_notify.notify_waiters();
    }
}

struct JobManagerInner {
    next_id: AtomicU64,
    jobs: Mutex<HashMap<String, Arc<JobEntry>>>,
}

impl Drop for JobManagerInner {
    fn drop(&mut self) {
        if let Ok(jobs) = self.jobs.lock() {
            for entry in jobs.values() {
                entry.stop();
            }
        }
    }
}

/// Manages detached long-running background shell jobs with bounded ring-buffered output
/// and guaranteed process-tree termination on `stop` or app exit.
#[derive(Clone)]
pub struct JobManager {
    inner: Arc<JobManagerInner>,
}

impl Default for JobManager {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for JobManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JobManager").finish()
    }
}

impl JobManager {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(JobManagerInner {
                next_id: AtomicU64::new(1),
                jobs: Mutex::new(HashMap::new()),
            }),
        }
    }

    /// Spawn `command` in `cwd` as a managed background process tree.
    pub fn spawn(
        &self,
        command: &str,
        cwd: &Path,
        shell: ShellKind,
    ) -> anyhow::Result<JobSnapshot> {
        let trimmed = command.trim();
        if trimmed.is_empty() {
            anyhow::bail!("background command cannot be empty");
        }
        let resolved_cwd = if cwd.as_os_str().is_empty() {
            std::env::current_dir().context("failed to determine current working directory")?
        } else {
            if !cwd.exists() || !cwd.is_dir() {
                anyhow::bail!("working directory does not exist: '{}'", cwd.display());
            }
            cwd.to_path_buf()
        };

        let id_num = self.inner.next_id.fetch_add(1, Ordering::Relaxed);
        let job_id = format!("job_{id_num}");
        let (program, args) = build_shell_invocation(trimmed, shell);

        let stdout_ring = Arc::new(Mutex::new(StreamRing::default()));
        let stderr_ring = Arc::new(Mutex::new(StreamRing::default()));
        let done_notify = Arc::new(Notify::new());

        let (mut child, killer) = spawn_isolated_child(&program, &args, &resolved_cwd)?;
        let child_stdout = child.stdout.take().context("missing piped stdout")?;
        let child_stderr = child.stderr.take().context("missing piped stderr")?;

        let entry = Arc::new(JobEntry {
            id: job_id.clone(),
            command: trimmed.to_string(),
            cwd: resolved_cwd,
            started_at: Instant::now(),
            finished_at: Mutex::new(None),
            status: Mutex::new(JobStatus::Running),
            stdout: Arc::clone(&stdout_ring),
            stderr: Arc::clone(&stderr_ring),
            killer: Mutex::new(Some(killer)),
            done_notify: Arc::clone(&done_notify),
        });

        self.inner
            .jobs
            .lock()
            .unwrap()
            .insert(job_id.clone(), Arc::clone(&entry));

        // Drain stdout/stderr on dedicated OS threads
        spawn_pipe_drainer(child_stdout, stdout_ring);
        spawn_pipe_drainer(child_stderr, stderr_ring);

        // Wait on child exit on dedicated OS thread
        let entry_wait = Arc::clone(&entry);
        std::thread::Builder::new()
            .name(format!("ota-{job_id}-wait"))
            .spawn(move || {
                let code = child.wait().ok().and_then(|s| s.code());
                {
                    let mut st = entry_wait.status.lock().unwrap();
                    if *st == JobStatus::Running {
                        *st = JobStatus::Exited(code);
                    }
                }
                {
                    let mut fin = entry_wait.finished_at.lock().unwrap();
                    if fin.is_none() {
                        *fin = Some(Instant::now());
                    }
                }
                entry_wait.killer.lock().unwrap().take();
                entry_wait.done_notify.notify_waiters();
            })
            .context("failed to spawn job waiter thread")?;

        Ok(entry.snapshot(DEFAULT_JOB_TAIL_LINES))
    }

    /// Return snapshots for all known jobs ordered by numeric job ID.
    pub fn list(&self, tail_lines: usize) -> Vec<JobSnapshot> {
        let mut entries: Vec<Arc<JobEntry>> = self
            .inner
            .jobs
            .lock()
            .unwrap()
            .values()
            .cloned()
            .collect();
        entries.sort_by_key(|e| {
            e.id.strip_prefix("job_")
                .and_then(|n| n.parse::<u64>().ok())
                .unwrap_or(0)
        });
        entries
            .into_iter()
            .map(|e| e.snapshot(tail_lines))
            .collect()
    }

    /// Return snapshot for a specific `job_id`.
    pub fn status(&self, job_id: &str, tail_lines: usize) -> anyhow::Result<JobSnapshot> {
        let entry = self
            .inner
            .jobs
            .lock()
            .unwrap()
            .get(job_id.trim())
            .cloned()
            .with_context(|| format!("unknown background job '{job_id}'"))?;
        Ok(entry.snapshot(tail_lines))
    }

    /// Wait up to `wait_secs` (clamped `[1, 60]`) for `job_id` to exit, waking immediately
    /// on completion or `cancel`.
    pub async fn wait(
        &self,
        job_id: &str,
        wait_secs: u64,
        tail_lines: usize,
        cancel: CancellationToken,
    ) -> anyhow::Result<JobSnapshot> {
        let entry = self
            .inner
            .jobs
            .lock()
            .unwrap()
            .get(job_id.trim())
            .cloned()
            .with_context(|| format!("unknown background job '{job_id}'"))?;

        let clamped = Duration::from_secs(wait_secs.clamp(1, MAX_JOB_WAIT_SECS));
        let notified = entry.done_notify.notified();
        if *entry.status.lock().unwrap() == JobStatus::Running {
            tokio::select! {
                biased;
                _ = cancel.cancelled() => {}
                _ = notified => {}
                _ = tokio::time::sleep(clamped) => {}
            }
        }
        Ok(entry.snapshot(tail_lines))
    }

    /// Terminate a running background job's entire process tree.
    pub fn stop(&self, job_id: &str) -> anyhow::Result<JobSnapshot> {
        let entry = self
            .inner
            .jobs
            .lock()
            .unwrap()
            .get(job_id.trim())
            .cloned()
            .with_context(|| format!("unknown background job '{job_id}'"))?;
        entry.stop();
        Ok(entry.snapshot(DEFAULT_JOB_TAIL_LINES))
    }

    /// Terminate all running background jobs.
    pub fn stop_all(&self) {
        let entries: Vec<Arc<JobEntry>> = self
            .inner
            .jobs
            .lock()
            .unwrap()
            .values()
            .cloned()
            .collect();
        for entry in entries {
            entry.stop();
        }
    }
}

fn spawn_pipe_drainer<R: Read + Send + 'static>(mut reader: R, ring: Arc<Mutex<StreamRing>>) {
    let _ = std::thread::Builder::new()
        .name("ota-job-pipe".into())
        .spawn(move || {
            let mut buf = [0u8; 8192];
            loop {
                match reader.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        ring.lock().unwrap().push(&buf[..n]);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
        });
}

fn spawn_isolated_child(
    program: &str,
    args: &[String],
    cwd: &Path,
) -> anyhow::Result<(std::process::Child, PlatformProcessKiller)> {
    let mut cmd = std::process::Command::new(program);
    cmd.args(args)
        .current_dir(cwd)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());

    for (k, v) in FORCED_NON_INTERACTIVE_ENV {
        cmd.env(k, v);
    }

    #[cfg(windows)]
    {
        use std::mem::size_of;
        use std::os::windows::io::AsRawHandle;
        use std::os::windows::process::CommandExt;
        use std::ptr::null;
        use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
        use windows_sys::Win32::System::JobObjects::{
            AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
            SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        };
        use windows_sys::Win32::System::Threading::{CREATE_NEW_PROCESS_GROUP, CREATE_NO_WINDOW};

        cmd.creation_flags(CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW);
        let child = cmd
            .spawn()
            .with_context(|| format!("failed to spawn background command '{program}'"))?;

        // SAFETY: Create Job Object configured with KILL_ON_JOB_CLOSE.
        let job_raw = unsafe { CreateJobObjectW(null(), null()) };
        if job_raw.is_null() {
            return Err(std::io::Error::last_os_error()).context("CreateJobObjectW failed");
        }

        // SAFETY: POD struct zero-initialized.
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        // SAFETY: `job_raw` is valid and `info` matches `JobObjectExtendedLimitInformation`.
        let set_ok = unsafe {
            SetInformationJobObject(
                job_raw,
                JobObjectExtendedLimitInformation,
                (&info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
                size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            )
        };
        if set_ok == 0 {
            let err = std::io::Error::last_os_error();
            unsafe { CloseHandle(job_raw) };
            return Err(err).context("SetInformationJobObject failed");
        }

        let proc_h = child.as_raw_handle() as HANDLE;
        // SAFETY: `job_raw` and `proc_h` are valid handles.
        let assigned = unsafe { AssignProcessToJobObject(job_raw, proc_h) };
        if assigned == 0 {
            let err = std::io::Error::last_os_error();
            unsafe { CloseHandle(job_raw) };
            return Err(err).context("AssignProcessToJobObject failed");
        }

        Ok((
            child,
            PlatformProcessKiller {
                job_handle: job_raw as isize,
            },
        ))
    }

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // SAFETY: `setsid()` is async-signal-safe before `exec`.
        unsafe {
            cmd.pre_exec(|| {
                if libc::setsid() == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let child = cmd
            .spawn()
            .with_context(|| format!("failed to spawn background command '{program}'"))?;
        let pgid = child.id() as libc::pid_t;
        Ok((child, PlatformProcessKiller { pgid }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn background_job_spawns_waits_and_stops_cleanly() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mgr = JobManager::new();

        #[cfg(windows)]
        let fast_cmd = "Write-Output 'bg_hello_1'; Start-Sleep -Milliseconds 50; Write-Output 'bg_hello_2'";
        #[cfg(not(windows))]
        let fast_cmd = "echo bg_hello_1; sleep 0.05; echo bg_hello_2";

        let started = mgr
            .spawn(fast_cmd, tmp.path(), ShellKind::Auto)
            .expect("spawn fast");
        assert_eq!(started.id, "job_1");

        let finished = mgr
            .wait(&started.id, 10, 50, CancellationToken::new())
            .await
            .expect("wait");
        assert_eq!(finished.status, JobStatus::Exited(Some(0)));
        assert!(finished.stdout_tail.contains("bg_hello_1"));
        assert!(finished.stdout_tail.contains("bg_hello_2"));

        #[cfg(windows)]
        let slow_cmd = "Start-Sleep -Seconds 30";
        #[cfg(not(windows))]
        let slow_cmd = "sleep 30";

        let slow = mgr
            .spawn(slow_cmd, tmp.path(), ShellKind::Auto)
            .expect("spawn slow");
        assert_eq!(slow.status, JobStatus::Running);
        let stopped = mgr.stop(&slow.id).expect("stop slow");
        assert_eq!(stopped.status, JobStatus::Stopped);
        assert_eq!(mgr.list(20).len(), 2);
    }
}
