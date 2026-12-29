use std::collections::HashSet;
use std::path::Path;

use anyhow::Context;

use crate::config::DEFAULT_NUM_CTX;
use crate::device::{self, DeviceContext, DeviceSliceConfig};
use crate::ollama::budget::{clamp_num_ctx, estimate_text_tokens, ContextBudgetInput};
use crate::ollama::types::{OllamaClientSettings, ShowResponse};
use crate::redaction;
use crate::storage::models::{KnowledgeEntry, KnowledgeScope, Message, Profile};
use crate::storage::Database;
use crate::tools::ToolRegistry;

/// Concise base system instructions tuned for 9B Q4_K_M tool-calling reliability.
pub const BASE_SYSTEM_INSTRUCTIONS: &str = "\
You are a local terminal & workspace assistant running inside a native desktop agent.\n\
\n\
Core Rules:\n\
- Be accurate and concise. Never fabricate file contents, command outputs, exit codes, or tool results.\n\
- Use flat JSON object arguments for the 8 available tools:\n\
  1. list_dir(path, max_entries?, include_hidden?): inspect directories before assuming paths.\n\
  2. search_files(query, path?, regex?, max_results?): search workspace files for text or regex matches.\n\
  3. read_file(path, start_line?, max_lines?): read bounded UTF-8 text slices (max 500 lines).\n\
  4. edit_file(path, old_text, new_text, replace_all?): surgically replace exact text in an existing file.\n\
  5. write_file(path, content, mode?): create or overwrite/append UTF-8 files atomically.\n\
  6. run_command(command, cwd?, timeout_secs?, background?): run non-interactive shell commands (set background=true for long/unbounded tasks).\n\
  7. search_knowledge(query, limit?): search saved local rules, CLI notes, and runbooks.\n\
  8. manage_job(action, job_id?, wait_secs?, tail_lines?): list, status, tail, wait, or stop background jobs.\n\
- Direct Answers vs. Tool/Goal Loop:\n\
  - For normal questions, explanations, or general chat that do not require inspecting files or running commands, answer directly without calling tools or emitting checklists.\n\
  - Only use the Goal & Self-Decision Loop for multi-step workspace or terminal tasks:\n\
    1. Recon first: inspect target files/paths and installed tools (`which`/`Get-Command`) before acting.\n\
    2. For multi-step goals, state a short checklist (`- [ ] step`, `- [x] step`) and update progress.\n\
    3. Branch on failure: if exit_code != 0, inspect `--help`/`Get-Help` or switch approaches—never repeat the exact same failing command. If timed_out=true or a task has unknown duration (e.g. brute-force/long build), re-run with `background=true` and monitor via `manage_job`.\n\
    4. Verify the final result with a check before concluding.\n\
- OS-Aware App Discovery (via run_command):\n\
  - Windows: `winget list`, `Get-StartApps`, `Get-Command <name>`.\n\
  - Linux: `dpkg-query -W`, `rpm -qa`, `pacman -Q`, `flatpak list`, `which <name>`.\n\
- Package Management (via run_command): always pass non-interactive flags \
(`winget install --accept-package-agreements --accept-source-agreements`, `apt-get install -y`, \
`dnf install -y`, `pacman -S --noconfirm`).\n\
- Bounded Docs Lookup (via run_command): prefer `<cmd> --help`, `Get-Help <cmd>`, or `man <cmd> | head -n 120`.\n\
- If a tool call is rejected or blocked by safety, respect the refusal and explain next steps or ask the user.";

/// Result of composing a system prompt + resolving explicit `@slug` knowledge references.
#[derive(Debug, Clone)]
pub struct ComposedPrompt {
    pub system_prompt: String,
    pub base_system_section: String,
    pub device_context_section: String,
    pub always_on_section: String,
    pub device_context: DeviceContext,
    pub always_on_entries: Vec<KnowledgeEntry>,
    pub resolved_on_demand: Vec<KnowledgeEntry>,
    pub attached_knowledge_text: String,
}

impl ComposedPrompt {
    /// Compute [`ContextBudgetInput`] across all prompt sections, tool schemas, and thread history.
    pub fn budget_input(
        &self,
        history: &[Message],
        current_user_text: &str,
        settings: &OllamaClientSettings,
        show: Option<&ShowResponse>,
        tools_enabled: bool,
    ) -> ContextBudgetInput {
        self.budget_input_with_compaction(
            history,
            0,
            0,
            current_user_text,
            settings,
            show,
            tools_enabled,
        )
    }

    /// Compute [`ContextBudgetInput`] accounting for an active thread's compacted memory summary
    /// (`compacted_token_estimate`) and excluding already-compacted messages (`seq <= compacted_until_seq`).
    #[allow(clippy::too_many_arguments)]
    pub fn budget_input_with_compaction(
        &self,
        history: &[Message],
        compacted_until_seq: i64,
        compacted_token_estimate: i64,
        current_user_text: &str,
        settings: &OllamaClientSettings,
        show: Option<&ShowResponse>,
        tools_enabled: bool,
    ) -> ContextBudgetInput {
        let base_system_tokens = estimate_text_tokens(&self.base_system_section);
        let device_context_tokens = estimate_text_tokens(&self.device_context_section);
        let always_on_rules_tokens = estimate_text_tokens(&self.always_on_section);
        let attached_knowledge_tokens = estimate_text_tokens(&self.attached_knowledge_text);
        let tool_schema_tokens = if tools_enabled {
            ToolRegistry::schema_token_estimate()
        } else {
            0
        };

        let mut history_tokens: u32 = u32::try_from(compacted_token_estimate.max(0)).unwrap_or(0);
        for msg in history {
            if msg.seq <= compacted_until_seq {
                continue;
            }
            history_tokens = history_tokens
                .saturating_add(u32::try_from(msg.token_estimate.max(0)).unwrap_or(0));
            if msg.token_estimate <= 0 && !msg.content.is_empty() {
                history_tokens = history_tokens.saturating_add(estimate_text_tokens(&msg.content));
            }
        }
        if !current_user_text.is_empty() {
            history_tokens = history_tokens.saturating_add(estimate_text_tokens(current_user_text));
        }

        let requested_ctx = settings.options.num_ctx.unwrap_or(DEFAULT_NUM_CTX);
        let effective_num_ctx = clamp_num_ctx(requested_ctx, show);
        let serving_context_length = show.and_then(|s| s.serving_context_length);

        ContextBudgetInput {
            base_system_tokens,
            device_context_tokens,
            always_on_rules_tokens,
            attached_knowledge_tokens,
            tool_schema_tokens,
            conversation_history_tokens: history_tokens,
            effective_num_ctx,
            serving_context_length,
        }
    }
}

/// Composes system prompts, redacted device context, scoped `always_on` rules,
/// and explicit `@slug` on-demand knowledge references.
#[derive(Debug, Clone, Default)]
pub struct SystemPromptComposer;

impl SystemPromptComposer {
    pub fn new() -> Self {
        Self
    }

    /// Compose the full system prompt, resolve `@slug` references in `user_text`,
    /// and scrub all user/device/knowledge text with `dynamic_secrets`.
    pub async fn compose(
        &self,
        db: &Database,
        profile: &Profile,
        cwd: &Path,
        device_slices: &DeviceSliceConfig,
        user_text: &str,
        dynamic_secrets: &[String],
    ) -> anyhow::Result<ComposedPrompt> {
        let secret_refs: Vec<&str> = dynamic_secrets.iter().map(String::as_str).collect();
        let scrub = |s: &str| redaction::scrub_with_secrets(s, &secret_refs);

        // 1. Base system prompt + optional profile.system_prompt
        let mut base_system_section = BASE_SYSTEM_INSTRUCTIONS.to_string();
        let profile_prompt = profile.system_prompt.trim();
        if !profile_prompt.is_empty() {
            base_system_section.push_str("\n\n[Profile Instructions]\n");
            base_system_section.push_str(&scrub(profile_prompt));
        }

        // 2. Collect and render redacted DeviceContext
        let cwd_owned = cwd.to_path_buf();
        let slices_copy = *device_slices;
        let device_context =
            tokio::task::spawn_blocking(move || device::collect(&cwd_owned, &slices_copy))
                .await
                .context("device::collect blocking task failed")?;
        let device_context_section =
            device::render_device_context(&device_context, device_slices, &secret_refs);

        // 3. Load scoped always_on rules
        let current_os = KnowledgeScope::current_os();
        let always_on_bundle = db
            .list_always_on_for_context_async(profile.id.clone(), current_os)
            .await?;
        let always_on_section =
            format_always_on_section(&always_on_bundle.entries, &secret_refs);

        // Combine system prompt
        let mut system_parts = vec![base_system_section.clone(), device_context_section.clone()];
        if !always_on_section.is_empty() {
            system_parts.push(always_on_section.clone());
        }
        let system_prompt = system_parts.join("\n\n");

        // 4. Resolve explicit `@slug` on-demand knowledge references
        let slugs = extract_at_slugs(user_text);
        let resolved_on_demand =
            resolve_slugs_for_context(db, &slugs, &profile.id, current_os).await?;
        let attached_knowledge_text =
            format_on_demand_section(&resolved_on_demand, &secret_refs);

        Ok(ComposedPrompt {
            system_prompt,
            base_system_section,
            device_context_section,
            always_on_section,
            device_context,
            always_on_entries: always_on_bundle.entries,
            resolved_on_demand,
            attached_knowledge_text,
        })
    }
}

/// Extract distinct `@slug` references from user text (e.g. `@ps-utf8`), ignoring emails.
pub fn extract_at_slugs(text: &str) -> Vec<String> {
    let mut slugs = Vec::new();
    let mut seen = HashSet::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        if bytes[i] == b'@' {
            let preceded_by_ident = i > 0
                && (bytes[i - 1].is_ascii_alphanumeric()
                    || bytes[i - 1] == b'_'
                    || bytes[i - 1] == b'.'
                    || bytes[i - 1] == b'-');
            if !preceded_by_ident {
                let start = i + 1;
                let mut end = start;
                while end < bytes.len()
                    && (bytes[end].is_ascii_alphanumeric()
                        || bytes[end] == b'_'
                        || bytes[end] == b'-')
                {
                    end += 1;
                }
                if end > start {
                    let slug = &text[start..end];
                    if seen.insert(slug.to_string()) {
                        slugs.push(slug.to_string());
                    }
                    i = end;
                    continue;
                }
            }
        }
        i += 1;
    }

    slugs
}

async fn resolve_slugs_for_context(
    db: &Database,
    slugs: &[String],
    active_profile_id: &str,
    current_os: KnowledgeScope,
) -> anyhow::Result<Vec<KnowledgeEntry>> {
    if slugs.is_empty() {
        return Ok(Vec::new());
    }

    let slugs_owned = slugs.to_vec();
    let profile_id = active_profile_id.to_string();

    db.with_conn_async(move |conn| {
        let mut out = Vec::new();
        for slug in slugs_owned {
            let entry_opt: Option<KnowledgeEntry> = rusqlite::OptionalExtension::optional(
                conn.query_row(
                    "SELECT id, title, slug, scope, profile_id, mode, tags,
                            content, token_estimate, enabled, created_at, updated_at
                     FROM knowledge_entries
                     WHERE slug = ?1
                       AND enabled = 1
                       AND (
                           scope = 'Global'
                           OR (scope = 'Profile' AND profile_id = ?2)
                           OR scope = ?3
                       )",
                    rusqlite::params![slug, profile_id, current_os.as_str()],
                    |row| {
                        use std::str::FromStr;
                        let scope_str: String = row.get(3)?;
                        let scope = KnowledgeScope::from_str(&scope_str).map_err(|e| {
                            rusqlite::Error::FromSqlConversionFailure(
                                3,
                                rusqlite::types::Type::Text,
                                e.into(),
                            )
                        })?;
                        let mode_str: String = row.get(5)?;
                        let mode = crate::storage::models::KnowledgeMode::from_str(&mode_str)
                            .map_err(|e| {
                                rusqlite::Error::FromSqlConversionFailure(
                                    5,
                                    rusqlite::types::Type::Text,
                                    e.into(),
                                )
                            })?;
                        let enabled_int: i64 = row.get(9)?;
                        Ok(KnowledgeEntry {
                            id: row.get(0)?,
                            title: row.get(1)?,
                            slug: row.get(2)?,
                            scope,
                            profile_id: row.get(4)?,
                            mode,
                            tags: row.get(6)?,
                            content: row.get(7)?,
                            token_estimate: row.get(8)?,
                            enabled: enabled_int != 0,
                            created_at: row.get(10)?,
                            updated_at: row.get(11)?,
                        })
                    },
                ),
            )?;
            if let Some(entry) = entry_opt {
                out.push(entry);
            }
        }
        Ok(out)
    })
    .await
}

fn format_always_on_section(entries: &[KnowledgeEntry], dynamic_secrets: &[&str]) -> String {
    if entries.is_empty() {
        return String::new();
    }
    let mut lines = vec!["[Always-On Rules]".to_string()];
    for entry in entries {
        let content = redaction::scrub_with_secrets(entry.content.trim(), dynamic_secrets);
        let title = redaction::scrub_with_secrets(&entry.title, dynamic_secrets);
        lines.push(format!("### {} (@{}, scope={})\n{}", title, entry.slug, entry.scope.as_str(), content));
    }
    lines.join("\n\n")
}

fn format_on_demand_section(entries: &[KnowledgeEntry], dynamic_secrets: &[&str]) -> String {
    if entries.is_empty() {
        return String::new();
    }
    let mut lines = vec!["[Attached Knowledge]".to_string()];
    for entry in entries {
        let content = redaction::scrub_with_secrets(entry.content.trim(), dynamic_secrets);
        let title = redaction::scrub_with_secrets(&entry.title, dynamic_secrets);
        lines.push(format!("### @{} ({})\n{}", entry.slug, title, content));
    }
    lines.join("\n\n")
}

/// Format the outgoing user prompt text combining the user message and any resolved `@slug` attachments.
pub fn format_user_message_with_knowledge(
    user_text: &str,
    attached_knowledge_text: &str,
) -> String {
    if attached_knowledge_text.trim().is_empty() {
        user_text.to_string()
    } else if user_text.trim().is_empty() {
        attached_knowledge_text.to_string()
    } else {
        format!("{user_text}\n\n{attached_knowledge_text}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::models::{KnowledgeMode, NewKnowledgeEntry, NewProfile, SafetyMode};

    #[test]
    fn extracts_at_slugs_ignoring_emails() {
        let text = "Please check @ps-utf8 and @cli_pref, email user@example.com, and @ps-utf8 again.";
        assert_eq!(extract_at_slugs(text), vec!["ps-utf8", "cli_pref"]);
    }

    #[tokio::test]
    async fn composer_injects_device_always_on_and_resolves_at_slug() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let db = Database::open_in_memory(tmp.path().join("att")).expect("db");
        let profile = db
            .create_profile(NewProfile {
                name: "test".into(),
                base_url: "http://127.0.0.1:11434".into(),
                auth_bearer_token: Some("secret-tok-9999".into()),
                custom_headers_json: "{}".into(),
                default_model: "qwen3.5:9b".into(),
                safety_mode: SafetyMode::Review,
                system_prompt: "Prefer concise answers with token secret-tok-9999.".into(),
                ollama_options_json: "{}".into(),
                device_slices_json: "{}".into(),
            })
            .expect("profile");

        db.create_knowledge_entry(NewKnowledgeEntry {
            title: "Always Rule".into(),
            slug: "always-rule".into(),
            scope: KnowledgeScope::Global,
            profile_id: None,
            mode: KnowledgeMode::AlwaysOn,
            tags: "core".into(),
            content: "Always check exit codes.".into(),
            enabled: true,
        })
        .unwrap();

        db.create_knowledge_entry(NewKnowledgeEntry {
            title: "On Demand Rule".into(),
            slug: "ondemand-1".into(),
            scope: KnowledgeScope::current_os(),
            profile_id: None,
            mode: KnowledgeMode::OnDemand,
            tags: "cli".into(),
            content: "Use --help before running flags.".into(),
            enabled: true,
        })
        .unwrap();

        let composer = SystemPromptComposer::new();
        let secrets = profile.dynamic_secrets();
        let composed = composer
            .compose(
                &db,
                &profile,
                tmp.path(),
                &DeviceSliceConfig::default(),
                "Follow @ondemand-1 please",
                &secrets,
            )
            .await
            .expect("compose");

        assert!(composed.system_prompt.contains("[Device Context]"));
        assert!(composed.system_prompt.contains("Always check exit codes."));
        assert!(!composed.system_prompt.contains("secret-tok-9999"));
        assert!(composed.system_prompt.contains("[REDACTED_SECRET]"));
        assert_eq!(composed.resolved_on_demand.len(), 1);
        assert!(composed
            .attached_knowledge_text
            .contains("Use --help before running flags."));

        let budget = composed.budget_input(
            &[],
            "Follow @ondemand-1 please",
            &OllamaClientSettings::default(),
            None,
            true,
        );
        let report = budget.evaluate();
        assert!(report.total_tokens > 0);
        assert!(report.tool_schema_tokens > 0);
    }
}