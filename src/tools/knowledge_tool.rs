use anyhow::bail;
use serde::{Deserialize, Serialize};

use crate::storage::models::KnowledgeScope;
use crate::storage::Database;

/// Default maximum knowledge entries returned by `search_knowledge`.
pub const DEFAULT_KNOWLEDGE_LIMIT: usize = 5;
/// Hard ceiling on `limit` for `search_knowledge` (SPEC §6.1).
pub const MAX_KNOWLEDGE_LIMIT: usize = 10;

/// Arguments for the `search_knowledge` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchKnowledgeArgs {
    pub query: String,
    #[serde(default)]
    pub limit: Option<usize>,
}

/// Execute `search_knowledge` against local scoped FTS5 storage (`Global`, `Profile`, current OS),
/// clamping `limit` to `[1, 10]` (default `5`).
pub async fn execute_search_knowledge(
    db: &Database,
    args: &SearchKnowledgeArgs,
    active_profile_id: &str,
) -> anyhow::Result<String> {
    let query = args.query.trim();
    if query.is_empty() {
        bail!("search_knowledge 'query' cannot be empty");
    }

    let limit = args
        .limit
        .unwrap_or(DEFAULT_KNOWLEDGE_LIMIT)
        .clamp(1, MAX_KNOWLEDGE_LIMIT);

    let entries = db
        .search_knowledge_async(
            query.to_string(),
            active_profile_id.to_string(),
            KnowledgeScope::current_os(),
            limit,
        )
        .await?;

    if entries.is_empty() {
        return Ok(format!("No matching knowledge entries found for '{query}'."));
    }

    let mut out = Vec::with_capacity(entries.len() + 1);
    out.push(format!(
        "Found {} knowledge entries for '{}':",
        entries.len(),
        query
    ));
    for (idx, entry) in entries.iter().enumerate() {
        let tags_display = if entry.tags.trim().is_empty() {
            "none"
        } else {
            entry.tags.trim()
        };
        out.push(format!(
            "[{}] @{} | {} | scope={} | mode={} | tags={}\n{}",
            idx + 1,
            entry.slug,
            entry.title,
            entry.scope.as_str(),
            entry.mode.as_str(),
            tags_display,
            entry.content.trim()
        ));
    }

    Ok(out.join("\n\n"))
}
