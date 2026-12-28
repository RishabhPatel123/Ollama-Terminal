use crate::redaction;

use super::{DeviceContext, DeviceSliceConfig, WorkspaceSnippetKind};

/// Render a [`DeviceContext`] into an inspectable, deterministic text block filtered by
/// `slices` and scrubbed through [`redaction::scrub_with_secrets`].
///
/// Only sections enabled in `slices` are emitted. Static secret patterns and all
/// `dynamic_secrets` are scrubbed before returning.
pub fn render_device_context(
    ctx: &DeviceContext,
    slices: &DeviceSliceConfig,
    dynamic_secrets: &[&str],
) -> String {
    let mut lines: Vec<String> = Vec::new();
    lines.push("[Device Context]".to_string());

    if slices.include_os_arch {
        lines.push(format!(
            "os: {} | distro: {} | version: {} | arch: {}",
            ctx.os, ctx.distro, ctx.os_version, ctx.arch
        ));
    }

    if slices.include_hostname {
        lines.push(format!("hostname: {}", ctx.hostname));
    }

    if slices.include_shell_cwd {
        lines.push(format!("shell: {}", ctx.shell));
        lines.push(format!("cwd: {}", ctx.cwd));
    }

    if slices.include_elevation {
        lines.push(format!("elevated: {}", ctx.is_elevated));
    }

    for snippet in &ctx.workspace_snippets {
        let enabled = match snippet.kind {
            WorkspaceSnippetKind::DirListing => slices.include_dir_listing,
            WorkspaceSnippetKind::GitSummary => slices.include_git_summary,
        };
        if !enabled {
            continue;
        }
        lines.push(snippet.title.clone());
        if !snippet.content.is_empty() {
            lines.push(snippet.content.clone());
        }
    }

    if lines.len() == 1 {
        lines.push("(all device context slices disabled)".to_string());
    }

    let raw = lines.join("\n");
    redaction::scrub_with_secrets(&raw, dynamic_secrets)
}
