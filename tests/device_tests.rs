use std::fs;
use std::process::Command;

use tempfile::TempDir;

use ollama_term_agent::device::{
    collect, render_device_context, DeviceSliceConfig, WorkspaceSnippet, WorkspaceSnippetKind,
    MAX_DIR_LISTING_ENTRIES,
};

#[test]
fn collect_returns_valid_non_empty_device_metadata() {
    let tmp = TempDir::new().expect("temp dir");
    let slices = DeviceSliceConfig::default();

    let ctx = collect(tmp.path(), &slices);

    #[cfg(target_os = "windows")]
    assert_eq!(ctx.os, "windows");
    #[cfg(target_os = "linux")]
    assert_eq!(ctx.os, "linux");

    assert!(!ctx.os.is_empty(), "os must be non-empty");
    assert!(!ctx.distro.is_empty(), "distro must be non-empty");
    assert!(!ctx.os_version.is_empty(), "os_version must be non-empty");
    assert_eq!(ctx.arch, std::env::consts::ARCH);
    assert!(!ctx.arch.is_empty(), "arch must be non-empty");
    assert!(!ctx.hostname.is_empty(), "hostname must be non-empty");
    assert!(!ctx.shell.is_empty(), "shell must be non-empty");
    assert!(!ctx.cwd.is_empty(), "cwd must be non-empty");
    assert_eq!(ctx.cwd, tmp.path().to_string_lossy());

    // `is_elevated` is a valid boolean; ensure it serializes and renders cleanly.
    let _elevated: bool = ctx.is_elevated;
    assert!(
        ctx.workspace_snippets.is_empty(),
        "default slices disable dir_listing and git_summary"
    );
}

#[test]
fn slice_toggles_include_and_exclude_each_section_and_cap_dir_listing_at_30() {
    let tmp = TempDir::new().expect("temp dir");
    fs::create_dir(tmp.path().join("z_dir")).expect("create z_dir");
    fs::create_dir(tmp.path().join("a_dir")).expect("create a_dir");
    for i in 0..45 {
        fs::write(tmp.path().join(format!("file_{i:02}.txt")), b"ok").expect("write file");
    }

    let all_on = DeviceSliceConfig {
        include_os_arch: true,
        include_hostname: true,
        include_shell_cwd: true,
        include_elevation: true,
        include_dir_listing: true,
        include_git_summary: true,
    };

    // Build a deterministic context with both DirListing (from real fs) and GitSummary.
    let mut ctx = collect(tmp.path(), &all_on);
    assert_eq!(ctx.workspace_snippets.len(), 1);
    let dir_snippet = &ctx.workspace_snippets[0];
    assert_eq!(dir_snippet.kind, WorkspaceSnippetKind::DirListing);

    let listed_entries: Vec<&str> = dir_snippet.content.lines().collect();
    assert_eq!(
        listed_entries.len(),
        MAX_DIR_LISTING_ENTRIES,
        "dir listing must cap at 30 entries"
    );
    assert!(listed_entries.contains(&"a_dir/"));
    // Verify strictly sorted
    assert!(
        listed_entries.windows(2).all(|w| w[0] <= w[1]),
        "dir listing entries must be sorted: {listed_entries:?}"
    );
    assert!(dir_snippet.title.contains("showing 30 of 47 entries"));

    // Attach a synthetic GitSummary snippet to test toggling cleanly.
    ctx.workspace_snippets.push(WorkspaceSnippet {
        kind: WorkspaceSnippetKind::GitSummary,
        title: "git_summary:".to_string(),
        content: "branch: main | dirty: 3".to_string(),
    });

    let full_rendered = render_device_context(&ctx, &all_on, &[]);
    assert!(full_rendered.contains(&format!("os: {}", ctx.os)));
    assert!(full_rendered.contains(&format!("hostname: {}", ctx.hostname)));
    assert!(full_rendered.contains(&format!("shell: {}", ctx.shell)));
    assert!(full_rendered.contains(&format!("cwd: {}", ctx.cwd)));
    assert!(full_rendered.contains(&format!("elevated: {}", ctx.is_elevated)));
    assert!(full_rendered.contains("a_dir/"));
    assert!(full_rendered.contains("branch: main | dirty: 3"));

    // Disable each slice individually and verify exclusion.
    let no_os = DeviceSliceConfig {
        include_os_arch: false,
        ..all_on
    };
    let r_no_os = render_device_context(&ctx, &no_os, &[]);
    assert!(!r_no_os.contains("os: "));
    assert!(!r_no_os.contains("distro: "));
    assert!(r_no_os.contains("hostname: "));

    let no_host = DeviceSliceConfig {
        include_hostname: false,
        ..all_on
    };
    let r_no_host = render_device_context(&ctx, &no_host, &[]);
    assert!(!r_no_host.contains("hostname: "));
    assert!(r_no_host.contains("cwd: "));

    let no_shell_cwd = DeviceSliceConfig {
        include_shell_cwd: false,
        ..all_on
    };
    let r_no_shell = render_device_context(&ctx, &no_shell_cwd, &[]);
    assert!(!r_no_shell.contains("shell: "));
    assert!(!r_no_shell.contains("cwd: "));

    let no_elev = DeviceSliceConfig {
        include_elevation: false,
        ..all_on
    };
    let r_no_elev = render_device_context(&ctx, &no_elev, &[]);
    assert!(!r_no_elev.contains("elevated: "));

    let no_dir = DeviceSliceConfig {
        include_dir_listing: false,
        ..all_on
    };
    let r_no_dir = render_device_context(&ctx, &no_dir, &[]);
    assert!(!r_no_dir.contains("a_dir/"));
    assert!(r_no_dir.contains("branch: main | dirty: 3"));

    let no_git = DeviceSliceConfig {
        include_git_summary: false,
        ..all_on
    };
    let r_no_git = render_device_context(&ctx, &no_git, &[]);
    assert!(r_no_git.contains("a_dir/"));
    assert!(!r_no_git.contains("branch: main | dirty: 3"));

    let all_off = DeviceSliceConfig {
        include_os_arch: false,
        include_hostname: false,
        include_shell_cwd: false,
        include_elevation: false,
        include_dir_listing: false,
        include_git_summary: false,
    };
    let r_all_off = render_device_context(&ctx, &all_off, &[]);
    assert!(r_all_off.contains("all device context slices disabled"));
    assert!(!r_all_off.contains("os: "));
    assert!(!r_all_off.contains("hostname: "));
    assert!(!r_all_off.contains("cwd: "));
    assert!(!r_all_off.contains("elevated: "));
    assert!(!r_all_off.contains("a_dir/"));
    assert!(!r_all_off.contains("branch: main"));
}

#[test]
fn never_collects_or_emits_raw_process_env_variables() {
    let tmp = TempDir::new().expect("temp dir");
    let secret_key = "TEST_ENV_SECRET_XYZ";
    let secret_val = "supersecret_123_raw_env_value";

    // Set synthetic env variable in current process (safe in Rust 2021).
    std::env::set_var(secret_key, secret_val);

    let slices = DeviceSliceConfig {
        include_os_arch: true,
        include_hostname: true,
        include_shell_cwd: true,
        include_elevation: true,
        include_dir_listing: true,
        include_git_summary: true,
    };

    let ctx = collect(tmp.path(), &slices);
    let serialized = serde_json::to_string(&ctx).expect("serialize DeviceContext");
    let rendered = render_device_context(&ctx, &slices, &[]);

    std::env::remove_var(secret_key);

    assert!(
        !serialized.contains(secret_key) && !serialized.contains(secret_val),
        "DeviceContext must never collect process env vars"
    );
    assert!(
        !rendered.contains(secret_key) && !rendered.contains(secret_val),
        "render_device_context must never emit process env vars"
    );
}

#[test]
fn scrubs_static_and_dynamic_secrets_in_cwd_hostname_and_snippets() {
    let tmp = TempDir::new().expect("temp dir");
    let secret_dir = tmp
        .path()
        .join("API_TOKEN=ghp_12345678901234567890123456");
    fs::create_dir_all(&secret_dir).expect("create secret-named dir");
    fs::write(
        secret_dir.join("MY_SECRET_TOKEN=ghp_abcdef1234567890abcdef123456"),
        b"x",
    )
    .expect("create secret-named file");
    fs::write(secret_dir.join("dyn-custom-secret-val-9876.txt"), b"y")
        .expect("create dynamic secret file");

    let slices = DeviceSliceConfig {
        include_os_arch: true,
        include_hostname: true,
        include_shell_cwd: true,
        include_elevation: true,
        include_dir_listing: true,
        include_git_summary: false,
    };

    let mut ctx = collect(&secret_dir, &slices);
    // Simulate a hostname containing a secret token + dynamic secret.
    ctx.hostname = "host-Bearer rawhosttoken9999-dyn-host-secret".to_string();

    let rendered = render_device_context(
        &ctx,
        &slices,
        &["dyn-custom-secret-val-9876", "dyn-host-secret"],
    );

    assert!(
        !rendered.contains("ghp_12345678901234567890123456"),
        "GitHub token in cwd must be scrubbed: {rendered}"
    );
    assert!(
        !rendered.contains("ghp_abcdef1234567890abcdef123456"),
        "GitHub token in dir_listing snippet must be scrubbed: {rendered}"
    );
    assert!(
        !rendered.contains("rawhosttoken9999"),
        "Bearer token in hostname must be scrubbed: {rendered}"
    );
    assert!(
        !rendered.contains("dyn-custom-secret-val-9876"),
        "dynamic secret in workspace snippet must be scrubbed: {rendered}"
    );
    assert!(
        !rendered.contains("dyn-host-secret"),
        "dynamic secret in hostname must be scrubbed: {rendered}"
    );
    assert!(rendered.contains("[REDACTED]"));
    assert!(rendered.contains("[REDACTED_SECRET]"));
}

#[test]
fn git_summary_collects_branch_and_dirty_count_when_git_repo_present() {
    // Only test real git invocation if `git` binary exists on host.
    let git_available = Command::new("git")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    if !git_available {
        return;
    }

    let tmp = TempDir::new().expect("temp dir");
    let init_ok = Command::new("git")
        .arg("-C")
        .arg(tmp.path())
        .args(["init", "-b", "main"])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    if !init_ok {
        return;
    }

    fs::write(tmp.path().join("dirty1.txt"), b"hello").expect("write dirty1");
    fs::write(tmp.path().join("dirty2.txt"), b"world").expect("write dirty2");

    let slices = DeviceSliceConfig {
        include_git_summary: true,
        ..DeviceSliceConfig::default()
    };
    let ctx = collect(tmp.path(), &slices);
    let git_snippet = ctx
        .workspace_snippets
        .iter()
        .find(|s| s.kind == WorkspaceSnippetKind::GitSummary)
        .expect("git summary snippet should be collected");

    assert!(git_snippet.content.contains("branch: main"));
    assert!(git_snippet.content.contains("dirty: 2"));
    assert!(!git_snippet.content.contains("dirty1.txt"));
}
