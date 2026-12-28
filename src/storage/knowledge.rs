use std::collections::HashSet;
use std::str::FromStr;

use anyhow::{bail, Context};
use rusqlite::{params, OptionalExtension, Row};

use crate::storage::models::{
    KnowledgeEntry, KnowledgeMode, KnowledgeScope, NewKnowledgeEntry, UpdateKnowledgeEntry,
};
use crate::storage::{new_uuid, now_epoch_ms, Database};

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AlwaysOnKnowledgeBundle {
    pub entries: Vec<KnowledgeEntry>,
    pub total_tokens: i64,
}

/// Deterministic offline token estimator: `ceil(bytes / 4) + 4`.
pub fn estimate_tokens(text: &str) -> i64 {
    ((text.len().saturating_add(3)) / 4) as i64 + 4
}

/// Sanitize arbitrary user or model query text into a safe FTS5 `MATCH` expression.
///
/// Extracts alphanumeric/underscore runs, wraps each token in double quotes (`"token"`),
/// and joins them with ` OR `. Punctuation such as `-`, `:`, `*`, `^`, quotes, slashes,
/// or parentheses cannot cause FTS5 syntax errors. Returns `None` if no valid tokens exist.
pub fn sanitize_fts_query(raw: &str) -> Option<String> {
    let mut tokens: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut current = String::new();

    for ch in raw.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            current.push(ch);
        } else if !current.is_empty() {
            if seen.insert(current.clone()) {
                tokens.push(format!("\"{current}\""));
            }
            current.clear();
        }
    }

    if !current.is_empty() && seen.insert(current.clone()) {
        tokens.push(format!("\"{current}\""));
    }

    if tokens.is_empty() {
        None
    } else {
        Some(tokens.join(" OR "))
    }
}

impl Database {
    /// Insert a new scoped knowledge entry.
    pub fn create_knowledge_entry(&self, input: NewKnowledgeEntry) -> anyhow::Result<KnowledgeEntry> {
        let profile_id = normalize_scope_profile_id(input.scope, input.profile_id)?;
        let id = new_uuid();
        let now = now_epoch_ms();
        let token_estimate = estimate_tokens(&input.content);
        let enabled_int: i64 = if input.enabled { 1 } else { 0 };

        self.with_conn(|conn| {
            conn.execute(
                "INSERT INTO knowledge_entries (
                    id, title, slug, scope, profile_id, mode, tags,
                    content, token_estimate, enabled, created_at, updated_at
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
                params![
                    id,
                    input.title,
                    input.slug,
                    input.scope.as_str(),
                    profile_id,
                    input.mode.as_str(),
                    input.tags,
                    input.content,
                    token_estimate,
                    enabled_int,
                    now,
                    now,
                ],
            )
            .context("failed to insert knowledge entry")?;

            Ok(KnowledgeEntry {
                id,
                title: input.title,
                slug: input.slug,
                scope: input.scope,
                profile_id,
                mode: input.mode,
                tags: input.tags,
                content: input.content,
                token_estimate,
                enabled: input.enabled,
                created_at: now,
                updated_at: now,
            })
        })
    }

    /// Update an existing scoped knowledge entry and recompute `token_estimate`.
    pub fn update_knowledge_entry(
        &self,
        input: UpdateKnowledgeEntry,
    ) -> anyhow::Result<KnowledgeEntry> {
        let profile_id = normalize_scope_profile_id(input.scope, input.profile_id)?;
        let updated_at = now_epoch_ms();
        let token_estimate = estimate_tokens(&input.content);
        let enabled_int: i64 = if input.enabled { 1 } else { 0 };

        self.with_conn(|conn| {
            let created_at: Option<i64> = conn
                .query_row(
                    "SELECT created_at FROM knowledge_entries WHERE id = ?1",
                    params![input.id],
                    |row| row.get(0),
                )
                .optional()?;

            let Some(created_at) = created_at else {
                bail!("knowledge entry not found: {}", input.id);
            };

            conn.execute(
                "UPDATE knowledge_entries SET
                    title = ?2,
                    slug = ?3,
                    scope = ?4,
                    profile_id = ?5,
                    mode = ?6,
                    tags = ?7,
                    content = ?8,
                    token_estimate = ?9,
                    enabled = ?10,
                    updated_at = ?11
                 WHERE id = ?1",
                params![
                    input.id,
                    input.title,
                    input.slug,
                    input.scope.as_str(),
                    profile_id,
                    input.mode.as_str(),
                    input.tags,
                    input.content,
                    token_estimate,
                    enabled_int,
                    updated_at,
                ],
            )
            .context("failed to update knowledge entry")?;

            Ok(KnowledgeEntry {
                id: input.id,
                title: input.title,
                slug: input.slug,
                scope: input.scope,
                profile_id,
                mode: input.mode,
                tags: input.tags,
                content: input.content,
                token_estimate,
                enabled: input.enabled,
                created_at,
                updated_at,
            })
        })
    }

    /// Fetch a knowledge entry by ID.
    pub fn get_knowledge_entry(&self, id: &str) -> anyhow::Result<Option<KnowledgeEntry>> {
        self.with_conn(|conn| {
            conn.query_row(
                "SELECT id, title, slug, scope, profile_id, mode, tags,
                        content, token_estimate, enabled, created_at, updated_at
                 FROM knowledge_entries WHERE id = ?1",
                params![id],
                row_to_knowledge_entry,
            )
            .optional()
            .context("failed to fetch knowledge entry")
        })
    }

    /// Fetch a knowledge entry by unique slug (used for `@slug` references).
    pub fn get_knowledge_entry_by_slug(&self, slug: &str) -> anyhow::Result<Option<KnowledgeEntry>> {
        self.with_conn(|conn| {
            conn.query_row(
                "SELECT id, title, slug, scope, profile_id, mode, tags,
                        content, token_estimate, enabled, created_at, updated_at
                 FROM knowledge_entries WHERE slug = ?1",
                params![slug],
                row_to_knowledge_entry,
            )
            .optional()
            .context("failed to fetch knowledge entry by slug")
        })
    }

    /// List all knowledge entries regardless of scope/enabled status (for manager UI).
    pub fn list_knowledge_entries(&self) -> anyhow::Result<Vec<KnowledgeEntry>> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, title, slug, scope, profile_id, mode, tags,
                        content, token_estimate, enabled, created_at, updated_at
                 FROM knowledge_entries
                 ORDER BY updated_at DESC, title ASC",
            )?;
            let rows = stmt
                .query_map([], row_to_knowledge_entry)?
                .collect::<Result<Vec<_>, _>>()?;
            Ok(rows)
        })
    }

    /// Toggle `enabled` flag on a knowledge entry.
    pub fn set_knowledge_enabled(&self, id: &str, enabled: bool) -> anyhow::Result<bool> {
        let now = now_epoch_ms();
        let enabled_int: i64 = if enabled { 1 } else { 0 };
        self.with_conn(|conn| {
            let affected = conn.execute(
                "UPDATE knowledge_entries SET enabled = ?2, updated_at = ?3 WHERE id = ?1",
                params![id, enabled_int, now],
            )?;
            Ok(affected > 0)
        })
    }

    /// Delete a knowledge entry by ID.
    pub fn delete_knowledge_entry(&self, id: &str) -> anyhow::Result<bool> {
        self.with_conn(|conn| {
            let affected =
                conn.execute("DELETE FROM knowledge_entries WHERE id = ?1", params![id])?;
            Ok(affected > 0)
        })
    }

    /// List enabled `always_on` entries matching `Global | Profile(active_profile_id) | current_os`
    /// and compute the combined token total.
    pub fn list_always_on_for_context(
        &self,
        active_profile_id: &str,
        current_os: KnowledgeScope,
    ) -> anyhow::Result<AlwaysOnKnowledgeBundle> {
        let os_scope = normalize_os_scope(current_os)?;
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, title, slug, scope, profile_id, mode, tags,
                        content, token_estimate, enabled, created_at, updated_at
                 FROM knowledge_entries k
                 WHERE k.enabled = 1
                   AND k.mode = 'always_on'
                   AND (
                       k.scope = 'Global'
                       OR (k.scope = 'Profile' AND k.profile_id = ?1)
                       OR k.scope = ?2
                   )
                 ORDER BY k.created_at ASC, k.slug ASC",
            )?;
            let entries = stmt
                .query_map(params![active_profile_id, os_scope.as_str()], row_to_knowledge_entry)?
                .collect::<Result<Vec<_>, _>>()?;
            let total_tokens = entries.iter().map(|e| e.token_estimate).sum();
            Ok(AlwaysOnKnowledgeBundle {
                entries,
                total_tokens,
            })
        })
    }

    /// Async wrapper for `list_always_on_for_context`.
    pub async fn list_always_on_for_context_async(
        &self,
        active_profile_id: String,
        current_os: KnowledgeScope,
    ) -> anyhow::Result<AlwaysOnKnowledgeBundle> {
        let db = self.clone();
        tokio::task::spawn_blocking(move || {
            db.list_always_on_for_context(&active_profile_id, current_os)
        })
        .await
        .context("list_always_on_for_context task failed")?
    }

    /// Search enabled knowledge entries via FTS5 with query sanitization and scope filtering
    /// (`Global | Profile(active_profile_id) | current_os`).
    pub fn search_knowledge(
        &self,
        query: &str,
        active_profile_id: &str,
        current_os: KnowledgeScope,
        limit: usize,
    ) -> anyhow::Result<Vec<KnowledgeEntry>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let Some(sanitized) = sanitize_fts_query(query) else {
            return Ok(Vec::new());
        };
        let os_scope = normalize_os_scope(current_os)?;
        let limit_i64 = limit.min(100) as i64;

        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT k.id, k.title, k.slug, k.scope, k.profile_id, k.mode, k.tags,
                        k.content, k.token_estimate, k.enabled, k.created_at, k.updated_at
                 FROM knowledge_fts
                 JOIN knowledge_entries k ON k.rowid = knowledge_fts.rowid
                 WHERE knowledge_fts MATCH ?1
                   AND k.enabled = 1
                   AND (
                       k.scope = 'Global'
                       OR (k.scope = 'Profile' AND k.profile_id = ?2)
                       OR k.scope = ?3
                   )
                 ORDER BY bm25(knowledge_fts), k.updated_at DESC
                 LIMIT ?4",
            )?;
            let rows = stmt
                .query_map(
                    params![sanitized, active_profile_id, os_scope.as_str(), limit_i64],
                    row_to_knowledge_entry,
                )?
                .collect::<Result<Vec<_>, _>>()?;
            Ok(rows)
        })
    }

    /// Async wrapper for `search_knowledge`.
    pub async fn search_knowledge_async(
        &self,
        query: String,
        active_profile_id: String,
        current_os: KnowledgeScope,
        limit: usize,
    ) -> anyhow::Result<Vec<KnowledgeEntry>> {
        let db = self.clone();
        tokio::task::spawn_blocking(move || {
            db.search_knowledge(&query, &active_profile_id, current_os, limit)
        })
        .await
        .context("search_knowledge task failed")?
    }
}

fn normalize_scope_profile_id(
    scope: KnowledgeScope,
    profile_id: Option<String>,
) -> anyhow::Result<Option<String>> {
    match scope {
        KnowledgeScope::Profile => match profile_id {
            Some(pid) if !pid.trim().is_empty() => Ok(Some(pid)),
            _ => bail!("Profile-scoped knowledge entry requires a non-empty profile_id"),
        },
        _ => Ok(None),
    }
}

fn normalize_os_scope(scope: KnowledgeScope) -> anyhow::Result<KnowledgeScope> {
    match scope {
        KnowledgeScope::OsWindows | KnowledgeScope::OsLinux => Ok(scope),
        other => bail!("expected OS knowledge scope (OS:Windows or OS:Linux), got {other}"),
    }
}

fn row_to_knowledge_entry(row: &Row<'_>) -> rusqlite::Result<KnowledgeEntry> {
    let scope_str: String = row.get(3)?;
    let scope = KnowledgeScope::from_str(&scope_str).map_err(|e| {
        rusqlite::Error::FromSqlConversionFailure(3, rusqlite::types::Type::Text, e.into())
    })?;

    let mode_str: String = row.get(5)?;
    let mode = KnowledgeMode::from_str(&mode_str).map_err(|e| {
        rusqlite::Error::FromSqlConversionFailure(5, rusqlite::types::Type::Text, e.into())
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_estimator_matches_ceil_div4_plus_4() {
        assert_eq!(estimate_tokens(""), 4);
        assert_eq!(estimate_tokens("a"), 5);
        assert_eq!(estimate_tokens("abcd"), 5);
        assert_eq!(estimate_tokens("abcde"), 6);
        assert_eq!(estimate_tokens("12345678"), 6);
    }

    #[test]
    fn sanitizes_fts_queries_with_punctuation() {
        assert_eq!(
            sanitize_fts_query("ps-utf8"),
            Some("\"ps\" OR \"utf8\"".to_string())
        );
        assert_eq!(
            sanitize_fts_query("--help"),
            Some("\"help\"".to_string())
        );
        assert_eq!(
            sanitize_fts_query("foo:bar \"quoted\" * ^"),
            Some("\"foo\" OR \"bar\" OR \"quoted\"".to_string())
        );
        assert_eq!(sanitize_fts_query("--- : \"\" () *"), None);
    }
}
