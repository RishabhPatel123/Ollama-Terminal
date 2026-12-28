use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use alacritty_terminal::grid::Dimensions;
use alacritty_terminal::term::Config as TermConfig;
use alacritty_terminal::vte::ansi::Processor;
use alacritty_terminal::Term;
use tempfile::TempDir;
use tokio::sync::RwLock;
use tokio_util::sync::CancellationToken;

/// Keeps normal runner tests parallel (`read()`) while giving the
/// tree-timeout test (`write()`) uncontended CPU within this binary so the
/// child sleeper spawns and records its PID before the timeout even on 2-vCPU CI VMs.
static EXEC_CPU_GATE: RwLock<()> = RwLock::const_new(());

use ollama_term_agent::exec::pty::{PtyDimensions, PtyEventListener};
use ollama_term_agent::exec::{
    CommandRequest, CommandRunner, InteractivePty, PtyConfig, PtyStatus, ShellKind,
    DEFAULT_MAX_OUTPUT_BYTES, DEFAULT_MAX_OUTPUT_LINES,
};

#[tokio::test]
async fn runner_separates_stdout_stderr_and_preserves_utf8_and_quotes() {
    let _gate = EXEC_CPU_GATE.read().await;
    let tmp = TempDir::new().expect("temp dir");
    let runner = CommandRunner::new();

    #[cfg(windows)]
    let cmd = r#"
        Write-Output 'stdout-"quoted"-''single''-✓-日本語'
        [Console]::Error.WriteLine('stderr-"err"-line-42')
    "#;

    #[cfg(unix)]
    let cmd = r#"
        printf 'stdout-"quoted"-'\''single'\''-✓-日本語\n'
        printf 'stderr-"err"-line-42\n' >&2
    "#;

    let req = CommandRequest::new(cmd, tmp.path()).with_timeout_secs(15);
    let out = runner
        .run(&req, CancellationToken::new())
        .await
        .expect("runner executes");

    assert_eq!(out.exit_code, Some(0));
    assert!(!out.timed_out);
    assert!(!out.cancelled);
    assert!(
        out.stdout.contains(r#"stdout-"quoted"-'single'-✓-日本語"#),
        "unexpected stdout: {:?}",
        out.stdout
    );
    assert!(
        !out.stdout.contains("stderr-"),
        "stderr leaked into stdout: {:?}",
        out.stdout
    );
    assert!(
        out.stderr.contains(r#"stderr-"err"-line-42"#),
        "unexpected stderr: {:?}",
        out.stderr
    );
    assert!(
        !out.stderr.contains("stdout-"),
        "stdout leaked into stderr: {:?}",
        out.stderr
    );
}

#[tokio::test]
async fn runner_preserves_exact_nonzero_exit_codes_for_native_and_shell_errors() {
    let _gate = EXEC_CPU_GATE.read().await;
    let tmp = TempDir::new().expect("temp dir");
    let runner = CommandRunner::new();

    // 1. Native executable non-zero exit code (42).
    #[cfg(windows)]
    let native_cmd = r#"cmd.exe /c "exit 42""#;
    #[cfg(unix)]
    let native_cmd = r#"sh -c 'exit 42'"#;

    let native_out = runner
        .run(
            &CommandRequest::new(native_cmd, tmp.path()).with_timeout_secs(15),
            CancellationToken::new(),
        )
        .await
        .expect("native exit command runs");
    assert_eq!(native_out.exit_code, Some(42));
    assert!(!native_out.timed_out);

    // 2. Shell cmdlet / builtin error without native executable.
    #[cfg(windows)]
    let shell_err_cmd =
        r#"Get-Item -Path 'C:\definitely_nonexistent_m6_test_path_987654321'"#;
    #[cfg(unix)]
    let shell_err_cmd = r#"ls /definitely_nonexistent_m6_test_path_987654321"#;

    let shell_out = runner
        .run(
            &CommandRequest::new(shell_err_cmd, tmp.path()).with_timeout_secs(15),
            CancellationToken::new(),
        )
        .await
        .expect("shell failure command runs");
    assert_ne!(
        shell_out.exit_code.unwrap_or(0),
        0,
        "expected non-zero exit code for shell error, got {:?}",
        shell_out
    );
    assert!(
        !shell_out.stderr.trim().is_empty(),
        "expected stderr diagnostic for shell error"
    );
}

#[tokio::test]
async fn runner_strips_ansi_and_sets_forced_non_interactive_env() {
    let _gate = EXEC_CPU_GATE.read().await;
    let tmp = TempDir::new().expect("temp dir");
    let runner = CommandRunner::new();

    #[cfg(windows)]
    let cmd = r#"
        $esc = [char]27
        Write-Output "${esc}[31;1mANSI_CLEAN_OK${esc}[0m"
        Write-Output "PAGER=$env:PAGER;TERM=$env:TERM;NO_COLOR=$env:NO_COLOR;CI=$env:CI;PIP_NO_INPUT=$env:PIP_NO_INPUT"
    "#;

    #[cfg(unix)]
    let cmd = r#"
        printf '\033[31;1mANSI_CLEAN_OK\033[0m\n'
        printf 'PAGER=%s;TERM=%s;NO_COLOR=%s;CI=%s;PIP_NO_INPUT=%s\n' "$PAGER" "$TERM" "$NO_COLOR" "$CI" "$PIP_NO_INPUT"
    "#;

    let out = runner
        .run(
            &CommandRequest::new(cmd, tmp.path()).with_timeout_secs(15),
            CancellationToken::new(),
        )
        .await
        .expect("runner executes");

    assert_eq!(out.exit_code, Some(0));
    assert!(!out.stdout.contains('\x1b'));
    assert!(out.stdout.contains("ANSI_CLEAN_OK"));
    assert!(
        out.stdout
            .contains("PAGER=cat;TERM=dumb;NO_COLOR=1;CI=true;PIP_NO_INPUT=1"),
        "unexpected env output: {:?}",
        out.stdout
    );
}

#[tokio::test]
async fn runner_bounds_output_to_12kib_and_250_lines() {
    let _gate = EXEC_CPU_GATE.read().await;
    let tmp = TempDir::new().expect("temp dir");
    let runner = CommandRunner::new();

    #[cfg(windows)]
    let cmd = r#"1..400 | ForEach-Object { "line-$_-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx" }"#;
    #[cfg(unix)]
    let cmd = r#"i=1; while [ $i -le 400 ]; do echo "line-$i-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"; i=$((i+1)); done"#;

    let out = runner
        .run(
            &CommandRequest::new(cmd, tmp.path()).with_timeout_secs(20),
            CancellationToken::new(),
        )
        .await
        .expect("runner executes");

    assert_eq!(out.exit_code, Some(0));
    assert!(
        out.stdout.len() <= DEFAULT_MAX_OUTPUT_BYTES,
        "stdout exceeded 12 KiB: {} bytes",
        out.stdout.len()
    );
    assert!(
        out.stdout.lines().count() <= DEFAULT_MAX_OUTPUT_LINES,
        "stdout exceeded 250 lines: {} lines",
        out.stdout.lines().count()
    );
    assert!(out.stdout_truncated_bytes > 0);
    assert!(out.stdout.contains("[truncated "));
    assert!(out.stdout.contains("line-1-"));
    assert!(out.stdout.contains("line-400-"));
}

#[cfg(windows)]
fn is_pid_alive(pid: u32) -> bool {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{
        GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
    };

    const STILL_ACTIVE_CODE: u32 = 259;

    // SAFETY: `OpenProcess` with `PROCESS_QUERY_LIMITED_INFORMATION` is safe for any PID.
    let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if handle.is_null() {
        return false;
    }

    let mut exit_code: u32 = 0;
    // SAFETY: `handle` is valid and `exit_code` is a valid out pointer.
    let ok = unsafe { GetExitCodeProcess(handle, &mut exit_code) };
    // SAFETY: `handle` was opened by `OpenProcess`.
    unsafe {
        CloseHandle(handle);
    }

    ok != 0 && exit_code == STILL_ACTIVE_CODE
}

#[cfg(unix)]
fn is_pid_alive(pid: u32) -> bool {
    // SAFETY: `kill(pid, 0)` probes process existence without sending a signal.
    let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
    if rc == 0 {
        return true;
    }
    let err = std::io::Error::last_os_error();
    err.raw_os_error() == Some(libc::EPERM)
}

#[tokio::test]
async fn runner_timeout_kills_entire_process_tree_promptly() {
    let _gate = EXEC_CPU_GATE.write().await;
    let tmp = TempDir::new().expect("temp dir");
    let pid_file = tmp.path().join("sleeper.pid");
    let pid_file_str = pid_file.to_string_lossy().into_owned();
    let runner = CommandRunner::new();

    #[cfg(windows)]
    let cmd = format!(
        r#"
        $psi = New-Object System.Diagnostics.ProcessStartInfo('cmd.exe', '/c ping -n 30 127.0.0.1 >nul')
        $psi.UseShellExecute = $false
        $psi.CreateNoWindow = $true
        $p = [System.Diagnostics.Process]::Start($psi)
        [System.IO.File]::WriteAllText('{0}', $p.Id.ToString())
        $p.WaitForExit()
        "#,
        pid_file_str.replace('\'', "''")
    );

    #[cfg(unix)]
    let cmd = format!(
        r#"sleep 30 & echo $! > '{0}'; wait"#,
        pid_file_str.replace('\'', "'\\''")
    );

    let req = CommandRequest::new(cmd, tmp.path())
        .with_shell(ShellKind::Auto)
        .with_timeout_secs(2);

    let started = Instant::now();
    let out = runner
        .run(&req, CancellationToken::new())
        .await
        .expect("timeout run completes");
    let elapsed = started.elapsed();

    assert!(out.timed_out, "expected timed_out == true, got {:?}", out);
    assert!(!out.cancelled);
    assert!(
        elapsed < Duration::from_secs(8),
        "timeout took too long ({elapsed:?}), child sleeper may not have been killed"
    );

    let pid_raw = std::fs::read_to_string(&pid_file)
        .expect("sleeper pid file should have been written before timeout");
    let child_pid: u32 = pid_raw.trim().parse().expect("valid numeric child PID");

    // Give the OS kernel a brief moment to finalize process termination teardown.
    let deadline = Instant::now() + Duration::from_secs(2);
    while is_pid_alive(child_pid) && Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    assert!(
        !is_pid_alive(child_pid),
        "child sleeper process {child_pid} survived process-tree timeout kill"
    );
}

#[tokio::test]
async fn runner_cancellation_token_kills_active_process_tree_promptly() {
    let _gate = EXEC_CPU_GATE.read().await;
    let tmp = TempDir::new().expect("temp dir");
    let runner = CommandRunner::new();

    #[cfg(windows)]
    let cmd = r#"Start-Sleep -Seconds 30"#;
    #[cfg(unix)]
    let cmd = r#"sleep 30"#;

    let cancel = CancellationToken::new();
    let cancel_trigger = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(250)).await;
        cancel_trigger.cancel();
    });

    let req = CommandRequest::new(cmd, tmp.path()).with_timeout_secs(30);
    let started = Instant::now();
    let out = runner.run(&req, cancel).await.expect("cancelled run completes");
    let elapsed = started.elapsed();

    assert!(out.cancelled, "expected cancelled == true, got {:?}", out);
    assert!(!out.timed_out);
    assert!(
        elapsed < Duration::from_secs(5),
        "cancellation took too long: {elapsed:?}"
    );
}

#[test]
fn interactive_pty_spawns_runs_command_resizes_and_drops_cleanly() {
    let _gate = EXEC_CPU_GATE.blocking_read();
    let tmp = TempDir::new().expect("temp dir");
    let repaints = Arc::new(AtomicUsize::new(0));
    let repaints_cb = repaints.clone();

    let cfg = PtyConfig {
        rows: 24,
        cols: 80,
        cwd: tmp.path().to_path_buf(),
        shell: None,
        tail_capacity: 500,
        dynamic_secrets: vec!["my-secret-token-xyz".to_string()],
    };

    let mut pty = InteractivePty::spawn(
        cfg,
        Some(Arc::new(move || {
            repaints_cb.fetch_add(1, Ordering::Relaxed);
        })),
    )
    .expect("spawn interactive PTY");

    assert_eq!(pty.status(), PtyStatus::Running);

    pty.resize(30, 100).expect("resize PTY succeeds");
    {
        let term = pty.term().lock();
        assert_eq!(term.grid().screen_lines(), 30);
        assert_eq!(term.grid().columns(), 100);
    }

    pty.send_command_line("echo PTY_M6_TEST_OK")
        .expect("send echo command line");
    pty.send_command_line("echo my-secret-token-xyz")
        .expect("send secret echo command line");

    let deadline = Instant::now() + Duration::from_secs(10);
    let mut rendered_ok = false;
    let mut secret_scrubbed = false;
    while Instant::now() < deadline {
        let tail = pty.tail_lines(80);
        if tail.contains("PTY_M6_TEST_OK") {
            rendered_ok = true;
            if tail.contains("[REDACTED_SECRET]") && !tail.contains("my-secret-token-xyz") {
                secret_scrubbed = true;
                break;
            }
        }
        std::thread::sleep(Duration::from_millis(50));
    }

    assert!(
        rendered_ok,
        "expected PTY_M6_TEST_OK in tail_lines, got:\n{}",
        pty.tail_lines(80)
    );
    assert!(
        secret_scrubbed,
        "expected dynamic secret to be scrubbed in tail_lines, got:\n{}",
        pty.tail_lines(80)
    );
    assert!(
        repaints.load(Ordering::Relaxed) > 0,
        "expected repaint callback to be invoked on PTY output"
    );

    // Verify clean restart + Drop teardown without hanging.
    let restart_cfg = PtyConfig {
        rows: 24,
        cols: 80,
        cwd: tmp.path().to_path_buf(),
        ..Default::default()
    };
    pty.restart(restart_cfg, None).expect("restart PTY");
    assert_eq!(pty.status(), PtyStatus::Running);

    let drop_start = Instant::now();
    drop(pty);
    assert!(
        drop_start.elapsed() < Duration::from_secs(5),
        "InteractivePty::drop hung for {:?}",
        drop_start.elapsed()
    );
}

#[test]
fn pty_event_listener_answers_dsr_esc_6n_and_color_request_without_gui_loop() {
    let (writer_tx, writer_rx) = mpsc::channel::<Vec<u8>>();
    let status = Arc::new(Mutex::new(PtyStatus::Running));
    let repaints = Arc::new(AtomicUsize::new(0));
    let repaints_cb = repaints.clone();

    let listener = PtyEventListener::new(
        writer_tx,
        Some(Arc::new(move || {
            repaints_cb.fetch_add(1, Ordering::Relaxed);
        })),
        status,
    );

    let mut term = Term::new(TermConfig::default(), &PtyDimensions::new(24, 80), listener);
    let mut processor: Processor = Processor::new();

    // Move cursor to row 5, col 12 (1-indexed CSI 5;12H) then query DSR (ESC[6n).
    processor.advance(&mut term, b"\x1b[5;12H\x1b[6n");

    let dsr_bytes = writer_rx
        .recv_timeout(Duration::from_millis(250))
        .expect("DSR ESC[6n must write response directly to PTY writer channel");
    let dsr_str = String::from_utf8(dsr_bytes).expect("valid UTF-8 DSR");
    assert_eq!(dsr_str, "\x1b[5;12R");

    // Query foreground color via OSC 10 (ColorRequest) -> must also respond directly on writer channel.
    processor.advance(&mut term, b"\x1b]10;?\x07");
    let color_bytes = writer_rx
        .recv_timeout(Duration::from_millis(250))
        .expect("OSC 10 ColorRequest must write response directly to PTY writer channel");
    let color_str = String::from_utf8(color_bytes).expect("valid UTF-8 color response");
    assert!(
        color_str.starts_with("\x1b]10;rgb:"),
        "unexpected ColorRequest response: {color_str:?}"
    );
}
