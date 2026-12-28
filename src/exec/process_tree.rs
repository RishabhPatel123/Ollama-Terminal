use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::Context;
use tokio_util::sync::CancellationToken;

/// Maximum raw bytes buffered per stream before further bytes are drained & discarded.
/// Keeps memory bounded even if a noisy command outputs gigabytes before truncation.
const MAX_RAW_PIPE_BUFFER_BYTES: usize = 8 * 1024 * 1024;

/// Raw outcome from executing a process tree under timeout & cancellation control.
#[derive(Debug, Clone)]
pub struct ProcessTreeResult {
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub cancelled: bool,
    pub duration_ms: u64,
    pub stdout_bytes: Vec<u8>,
    pub stderr_bytes: Vec<u8>,
}

/// Spawn `program` with `args` in `cwd` with `env_overrides`, enforcing process-tree
/// isolation and immediate tree termination on `timeout` or `cancel`.
pub async fn run_process_tree(
    program: &str,
    args: &[String],
    cwd: &Path,
    env_overrides: &[(&str, &str)],
    timeout: Duration,
    cancel: CancellationToken,
) -> anyhow::Result<ProcessTreeResult> {
    #[cfg(windows)]
    {
        run_process_tree_windows(program, args, cwd, env_overrides, timeout, cancel).await
    }
    #[cfg(unix)]
    {
        run_process_tree_unix(program, args, cwd, env_overrides, timeout, cancel).await
    }
    #[cfg(not(any(windows, unix)))]
    {
        anyhow::bail!("process_tree execution is only supported on Windows and Unix");
    }
}

#[cfg(windows)]
async fn run_process_tree_windows(
    program: &str,
    args: &[String],
    cwd: &Path,
    env_overrides: &[(&str, &str)],
    timeout: Duration,
    cancel: CancellationToken,
) -> anyhow::Result<ProcessTreeResult> {
    use std::collections::BTreeMap;
    use std::ffi::OsString;
    use std::fs::File;
    use std::io::Read;
    use std::mem::size_of;
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::io::FromRawHandle;
    use std::ptr::{null, null_mut};
    use std::sync::Arc;

    use windows_sys::Win32::Foundation::{
        CloseHandle, SetHandleInformation, HANDLE, HANDLE_FLAG_INHERIT, INVALID_HANDLE_VALUE,
        WAIT_OBJECT_0,
    };
    use windows_sys::Win32::Security::SECURITY_ATTRIBUTES;
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_ATTRIBUTE_NORMAL, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING,
    };
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, TerminateJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };
    use windows_sys::Win32::System::Pipes::CreatePipe;
    use windows_sys::Win32::System::Threading::{
        CreateProcessW, GetExitCodeProcess, ResumeThread, WaitForSingleObject,
        CREATE_NEW_PROCESS_GROUP, CREATE_NO_WINDOW, CREATE_SUSPENDED, CREATE_UNICODE_ENVIRONMENT,
        INFINITE, PROCESS_INFORMATION, STARTF_USESTDHANDLES, STARTUPINFOW,
    };

    const GENERIC_READ_ACCESS: u32 = 0x8000_0000;

    struct OwnedHandle(HANDLE);

    // SAFETY: Win32 kernel object handles (`HANDLE`) can be closed from any thread.
    unsafe impl Send for OwnedHandle {}
    // SAFETY: Win32 kernel object handles are thread-safe OS identifiers.
    unsafe impl Sync for OwnedHandle {}

    impl OwnedHandle {
        fn is_valid(h: HANDLE) -> bool {
            !h.is_null() && h != INVALID_HANDLE_VALUE
        }

        fn as_raw(&self) -> HANDLE {
            self.0
        }

        fn into_raw(self) -> HANDLE {
            let h = self.0;
            std::mem::forget(self);
            h
        }
    }

    impl Drop for OwnedHandle {
        fn drop(&mut self) {
            if Self::is_valid(self.0) {
                // SAFETY: `self.0` is a valid, unclosed Win32 handle owned by this wrapper.
                unsafe {
                    CloseHandle(self.0);
                }
                self.0 = null_mut();
            }
        }
    }

    fn to_wide_null(s: &std::ffi::OsStr) -> Vec<u16> {
        s.encode_wide().chain(std::iter::once(0)).collect()
    }

    fn quote_windows_arg(arg: &str) -> String {
        if !arg.is_empty() && !arg.contains([' ', '\t', '"', '\n', '\r']) {
            return arg.to_string();
        }
        let mut out = String::with_capacity(arg.len() + 2);
        out.push('"');
        let mut backslashes = 0usize;
        for ch in arg.chars() {
            match ch {
                '\\' => backslashes += 1,
                '"' => {
                    for _ in 0..(backslashes * 2 + 1) {
                        out.push('\\');
                    }
                    out.push('"');
                    backslashes = 0;
                }
                other => {
                    for _ in 0..backslashes {
                        out.push('\\');
                    }
                    backslashes = 0;
                    out.push(other);
                }
            }
        }
        for _ in 0..(backslashes * 2) {
            out.push('\\');
        }
        out.push('"');
        out
    }

    fn build_windows_env_block(overrides: &[(&str, &str)]) -> Vec<u16> {
        let mut merged: BTreeMap<String, (OsString, OsString)> = BTreeMap::new();
        for (k, v) in std::env::vars_os() {
            let key_upper = k.to_string_lossy().to_uppercase();
            if !key_upper.is_empty() && !key_upper.starts_with('=') {
                merged.insert(key_upper, (k, v));
            }
        }
        for (k, v) in overrides {
            let key_upper = k.to_uppercase();
            merged.insert(key_upper, (OsString::from(*k), OsString::from(*v)));
        }

        let mut block: Vec<u16> = Vec::with_capacity(4096);
        for (_, (k, v)) in merged {
            block.extend(k.encode_wide());
            block.push(b'=' as u16);
            block.extend(v.encode_wide());
            block.push(0);
        }
        if block.is_empty() {
            block.push(0);
        }
        block.push(0);
        block
    }

    fn create_inheritable_pipe() -> anyhow::Result<(OwnedHandle, OwnedHandle)> {
        let mut sa = SECURITY_ATTRIBUTES {
            nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: null_mut(),
            bInheritHandle: 1,
        };
        let mut read_h: HANDLE = null_mut();
        let mut write_h: HANDLE = null_mut();
        // SAFETY: `read_h`, `write_h`, and `sa` are valid pointers.
        let ok = unsafe { CreatePipe(&mut read_h, &mut write_h, &mut sa, 0) };
        if ok == 0 {
            return Err(std::io::Error::last_os_error()).context("CreatePipe failed");
        }
        let read_owned = OwnedHandle(read_h);
        let write_owned = OwnedHandle(write_h);

        // Prevent the child process from inheriting our read end of the pipe.
        // SAFETY: `read_owned` is a valid pipe handle.
        let no_inherit_ok =
            unsafe { SetHandleInformation(read_owned.as_raw(), HANDLE_FLAG_INHERIT, 0) };
        if no_inherit_ok == 0 {
            return Err(std::io::Error::last_os_error())
                .context("SetHandleInformation(read_pipe) failed");
        }
        Ok((read_owned, write_owned))
    }

    fn read_pipe_bounded(handle: OwnedHandle) -> Vec<u8> {
        // SAFETY: `handle` is a valid, uniquely owned readable Win32 pipe handle.
        let mut file = unsafe { File::from_raw_handle(handle.into_raw() as _) };
        let mut out = Vec::new();
        let mut chunk = [0u8; 8192];
        loop {
            match file.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    if out.len() < MAX_RAW_PIPE_BUFFER_BYTES {
                        let remaining = MAX_RAW_PIPE_BUFFER_BYTES - out.len();
                        out.extend_from_slice(&chunk[..n.min(remaining)]);
                    }
                    // Continue draining any extra bytes to EOF so the child never stalls on pipe write.
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        out
    }

    let started = Instant::now();

    // 1. Create Win32 Job Object configured with KILL_ON_JOB_CLOSE.
    // SAFETY: Null attributes and unnamed job object are valid.
    let job_raw = unsafe { CreateJobObjectW(null(), null()) };
    if !OwnedHandle::is_valid(job_raw) {
        return Err(std::io::Error::last_os_error()).context("CreateJobObjectW failed");
    }
    let job = Arc::new(OwnedHandle(job_raw));

    // SAFETY: `JOBOBJECT_EXTENDED_LIMIT_INFORMATION` is POD and zero-initialized.
    let mut job_info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
    job_info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    // SAFETY: `job` is a valid job object handle and `job_info` matches `JobObjectExtendedLimitInformation`.
    let set_job_ok = unsafe {
        SetInformationJobObject(
            job.as_raw(),
            JobObjectExtendedLimitInformation,
            (&job_info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
            size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        )
    };
    if set_job_ok == 0 {
        return Err(std::io::Error::last_os_error()).context("SetInformationJobObject failed");
    }

    // 2. Create stdout/stderr pipes and inheritable NUL stdin.
    let (stdout_read, stdout_write) = create_inheritable_pipe()?;
    let (stderr_read, stderr_write) = create_inheritable_pipe()?;

    let nul_path = to_wide_null(std::ffi::OsStr::new("NUL"));
    let mut sa_inherit = SECURITY_ATTRIBUTES {
        nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
        lpSecurityDescriptor: null_mut(),
        bInheritHandle: 1,
    };
    // SAFETY: `nul_path` is null-terminated and `sa_inherit` is valid.
    let nul_raw = unsafe {
        CreateFileW(
            nul_path.as_ptr(),
            GENERIC_READ_ACCESS,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            &mut sa_inherit,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            null_mut(),
        )
    };
    if !OwnedHandle::is_valid(nul_raw) {
        return Err(std::io::Error::last_os_error()).context("CreateFileW(NUL) failed");
    }
    let stdin_nul = OwnedHandle(nul_raw);

    // 3. Build command line, cwd, and environment block.
    let mut cmd_line_str = quote_windows_arg(program);
    for arg in args {
        cmd_line_str.push(' ');
        cmd_line_str.push_str(&quote_windows_arg(arg));
    }
    let mut cmd_line_wide: Vec<u16> = cmd_line_str.encode_utf16().chain(std::iter::once(0)).collect();
    let cwd_wide = to_wide_null(cwd.as_os_str());
    let env_block = build_windows_env_block(env_overrides);

    // SAFETY: `STARTUPINFOW` and `PROCESS_INFORMATION` are POD structs.
    let mut si: STARTUPINFOW = unsafe { std::mem::zeroed() };
    si.cb = size_of::<STARTUPINFOW>() as u32;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = stdin_nul.as_raw();
    si.hStdOutput = stdout_write.as_raw();
    si.hStdError = stderr_write.as_raw();

    // SAFETY: `PROCESS_INFORMATION` is POD.
    let mut pi: PROCESS_INFORMATION = unsafe { std::mem::zeroed() };

    let flags =
        CREATE_SUSPENDED | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT;

    // SAFETY: All pointers (`cmd_line_wide`, `env_block`, `cwd_wide`, `si`, `pi`) remain valid for the call.
    let created = unsafe {
        CreateProcessW(
            null(),
            cmd_line_wide.as_mut_ptr(),
            null(),
            null(),
            1, // bInheritHandles = TRUE
            flags,
            env_block.as_ptr().cast(),
            cwd_wide.as_ptr(),
            &si,
            &mut pi,
        )
    };

    // Parent must close child-side pipe ends & NUL handle immediately so pipes observe EOF on child exit.
    drop(stdin_nul);
    drop(stdout_write);
    drop(stderr_write);

    if created == 0 {
        return Err(std::io::Error::last_os_error())
            .with_context(|| format!("CreateProcessW failed for '{program}'"));
    }

    let process_handle = OwnedHandle(pi.hProcess);
    let thread_handle = OwnedHandle(pi.hThread);

    // 4. Assign suspended process to job BEFORE resuming thread (eliminates fork-before-assign race).
    // SAFETY: Both `job` and `process_handle` are valid kernel handles.
    let assigned = unsafe { AssignProcessToJobObject(job.as_raw(), process_handle.as_raw()) };
    if assigned == 0 {
        let err = std::io::Error::last_os_error();
        // SAFETY: Best-effort cleanup of suspended child before returning error.
        unsafe {
            TerminateJobObject(job.as_raw(), 1);
            windows_sys::Win32::System::Threading::TerminateProcess(process_handle.as_raw(), 1);
        }
        return Err(err).context("AssignProcessToJobObject failed");
    }

    // SAFETY: `thread_handle` is the primary suspended thread of the newly assigned child.
    let prev_suspend = unsafe { ResumeThread(thread_handle.as_raw()) };
    drop(thread_handle);
    if prev_suspend == u32::MAX {
        let err = std::io::Error::last_os_error();
        // SAFETY: Kill job if resuming the main thread failed.
        unsafe {
            TerminateJobObject(job.as_raw(), 1);
        }
        return Err(err).context("ResumeThread failed");
    }

    // 5. Drain stdout and stderr concurrently on dedicated blocking tasks.
    let stdout_task = tokio::task::spawn_blocking(move || read_pipe_bounded(stdout_read));
    let stderr_task = tokio::task::spawn_blocking(move || read_pipe_bounded(stderr_read));

    // Wait on the root process in a blocking task so Tokio workers never block.
    let mut wait_task = tokio::task::spawn_blocking(move || -> Option<i32> {
        // SAFETY: `process_handle` is a valid process handle owned exclusively by this task.
        let wait_rc = unsafe { WaitForSingleObject(process_handle.as_raw(), INFINITE) };
        if wait_rc != WAIT_OBJECT_0 {
            return None;
        }
        let mut code: u32 = 0;
        // SAFETY: `process_handle` has exited and `code` is a valid out pointer.
        let ok = unsafe { GetExitCodeProcess(process_handle.as_raw(), &mut code) };
        if ok != 0 {
            Some(code as i32)
        } else {
            None
        }
    });

    let mut timed_out = false;
    let mut cancelled = false;
    let mut exit_code = None;

    tokio::select! {
        res = &mut wait_task => {
            exit_code = res.ok().flatten();
        }
        _ = tokio::time::sleep(timeout) => {
            timed_out = true;
            // SAFETY: `job` is a valid Job Object handle; terminate the entire process tree.
            unsafe {
                TerminateJobObject(job.as_raw(), 1);
            }
        }
        _ = cancel.cancelled() => {
            cancelled = true;
            // SAFETY: `job` is a valid Job Object handle; terminate the entire process tree.
            unsafe {
                TerminateJobObject(job.as_raw(), 1);
            }
        }
    }

    if timed_out || cancelled {
        let _ = tokio::time::timeout(Duration::from_millis(750), wait_task).await;
    }

    // Allow pipe drain tasks to flush remaining bytes (or settle quickly after job termination).
    let drain_grace = if timed_out || cancelled {
        Duration::from_millis(750)
    } else {
        Duration::from_secs(2)
    };
    let stdout_bytes = tokio::time::timeout(drain_grace, stdout_task)
        .await
        .ok()
        .and_then(|r| r.ok())
        .unwrap_or_default();
    let stderr_bytes = tokio::time::timeout(drain_grace, stderr_task)
        .await
        .ok()
        .and_then(|r| r.ok())
        .unwrap_or_default();

    Ok(ProcessTreeResult {
        exit_code,
        timed_out,
        cancelled,
        duration_ms: started.elapsed().as_millis() as u64,
        stdout_bytes,
        stderr_bytes,
    })
}

#[cfg(unix)]
async fn run_process_tree_unix(
    program: &str,
    args: &[String],
    cwd: &Path,
    env_overrides: &[(&str, &str)],
    timeout: Duration,
    cancel: CancellationToken,
) -> anyhow::Result<ProcessTreeResult> {
    use std::process::Stdio;
    use tokio::io::AsyncReadExt;

    async fn read_async_bounded<R: tokio::io::AsyncRead + Unpin>(mut reader: R) -> Vec<u8> {
        let mut out = Vec::new();
        let mut chunk = [0u8; 8192];
        loop {
            match reader.read(&mut chunk).await {
                Ok(0) => break,
                Ok(n) => {
                    if out.len() < MAX_RAW_PIPE_BUFFER_BYTES {
                        let remaining = MAX_RAW_PIPE_BUFFER_BYTES - out.len();
                        out.extend_from_slice(&chunk[..n.min(remaining)]);
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        out
    }

    let started = Instant::now();

    let mut std_cmd = std::process::Command::new(program);
    std_cmd
        .args(args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    for (k, v) in env_overrides {
        std_cmd.env(k, v);
    }

    // Put child in its own session & process group (`pgid == pid`) so `killpg` kills all descendants.
    // SAFETY: `setsid()` is async-signal-safe and called in `pre_exec` prior to `exec`.
    unsafe {
        use std::os::unix::process::CommandExt;
        std_cmd.pre_exec(|| {
            if libc::setsid() == -1 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }

    let mut cmd = tokio::process::Command::from(std_cmd);
    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed to spawn '{program}'"))?;

    let pgid = child
        .id()
        .context("spawned Unix child process missing PID")? as libc::pid_t;

    let stdout = child.stdout.take().context("missing piped stdout")?;
    let stderr = child.stderr.take().context("missing piped stderr")?;

    let stdout_task = tokio::spawn(read_async_bounded(stdout));
    let stderr_task = tokio::spawn(read_async_bounded(stderr));

    let mut timed_out = false;
    let mut cancelled = false;
    let mut exit_code = None;

    tokio::select! {
        status_res = child.wait() => {
            if let Ok(status) = status_res {
                exit_code = status.code();
            }
        }
        _ = tokio::time::sleep(timeout) => {
            timed_out = true;
            // SAFETY: `pgid` is a dedicated session/process-group leader created via `setsid()`.
            unsafe {
                libc::killpg(pgid, libc::SIGKILL);
            }
            let _ = tokio::time::timeout(Duration::from_millis(750), child.wait()).await;
        }
        _ = cancel.cancelled() => {
            cancelled = true;
            // SAFETY: `pgid` is a dedicated session/process-group leader created via `setsid()`.
            unsafe {
                libc::killpg(pgid, libc::SIGKILL);
            }
            let _ = tokio::time::timeout(Duration::from_millis(750), child.wait()).await;
        }
    }

    let drain_grace = if timed_out || cancelled {
        Duration::from_millis(750)
    } else {
        Duration::from_secs(2)
    };
    let stdout_bytes = tokio::time::timeout(drain_grace, stdout_task)
        .await
        .ok()
        .and_then(|r| r.ok())
        .unwrap_or_default();
    let stderr_bytes = tokio::time::timeout(drain_grace, stderr_task)
        .await
        .ok()
        .and_then(|r| r.ok())
        .unwrap_or_default();

    Ok(ProcessTreeResult {
        exit_code,
        timed_out,
        cancelled,
        duration_ms: started.elapsed().as_millis() as u64,
        stdout_bytes,
        stderr_bytes,
    })
}
