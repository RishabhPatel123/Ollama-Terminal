use std::str::FromStr;

use anyhow::Context;
use rusqlite::{params, OptionalExtension, Row, TransactionBehavior};

use crate::redaction::{scrub_opt_with_secrets, scrub_with_secrets};
use crate::storage::models::{Message, MessageRole, NewMessage, Thread};
use crate::storage::{new_uuid, now_epoch_ms, Database};

impl Database {
    /// Create a new chat thread under `profile_id`.
    pub fn create_thread(
        &self,
        profile_id: &str,
        title: impl Into<String>,
        model_override: Option<String>,
    ) -> anyhow::Result<Thread> {
        let id = new_uuid();
        let title = title.into();
        let now = now_epoch_ms();

        self.with_conn(|conn| {
            conn.execute(
                "INSERT INTO threads (id, profile_id, title, model_override, created_at, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![id, profile_id, title, model_override, now, now],
            )
            .context("failed to insert thread")?;

            Ok(Thread {
                id,
                profile_id: profile_id.to_string(),
                title,
                model_override,
                compacted_summary: None,
                compacted_until_seq: 0,
                compacted_token_estimate: 0,
                created_at: now,
                updated_at: now,
            })
        })
    }

    /// Fetch a thread by ID.
    pub fn get_thread(&self, id: &str) -> anyhow::Result<Option<Thread>> {
        self.with_conn(|conn| {
            conn.query_row(
                "SELECT id, profile_id, title, model_override,
                        compacted_summary, compacted_until_seq, compacted_token_estimate,
                        created_at, updated_at
                 FROM threads WHERE id = ?1",
                params![id],
                row_to_thread,
            )
            .optional()
            .context("failed to fetch thread")
        })
    }

    /// Async wrapper for `get_thread`.
    pub async fn get_thread_async(&self, id: String) -> anyhow::Result<Option<Thread>> {
        let db = self.clone();
        tokio::task::spawn_blocking(move || db.get_thread(&id))
            .await
            .context("get_thread blocking task failed")?
    }

    /// List all threads belonging to `profile_id`, ordered by most recently updated.
    pub fn list_threads_for_profile(&self, profile_id: &str) -> anyhow::Result<Vec<Thread>> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, profile_id, title, model_override,
                        compacted_summary, compacted_until_seq, compacted_token_estimate,
                        created_at, updated_at
                 FROM threads
                 WHERE profile_id = ?1
                 ORDER BY updated_at DESC, created_at DESC",
            )?;
            let rows = stmt
                .query_map(params![profile_id], row_to_thread)?
                .collect::<Result<Vec<_>, _>>()?;
            Ok(rows)
        })
    }

    /// Persist AI-compacted memory summary and cutoff sequence on a thread without deleting
    /// underlying rows from `messages`. Scrubs summary text prior to writing.
    pub fn update_thread_compaction(
        &self,
        thread_id: &str,
        summary: &str,
        compacted_until_seq: i64,
        token_estimate: i64,
        dynamic_secrets: &[&str],
    ) -> anyhow::Result<Thread> {
        let scrubbed_summary = scrub_with_secrets(summary, dynamic_secrets);
        let now = now_epoch_ms();
        self.with_conn(|conn| {
            let affected = conn.execute(
                "UPDATE threads
                 SET compacted_summary = ?2,
                     compacted_until_seq = ?3,
                     compacted_token_estimate = ?4,
                     updated_at = ?5
                 WHERE id = ?1",
                params![
                    thread_id,
                    scrubbed_summary,
                    compacted_until_seq,
                    token_estimate.max(0),
                    now
                ],
            )?;
            if affected == 0 {
                anyhow::bail!("thread '{thread_id}' not found");
            }
            conn.query_row(
                "SELECT id, profile_id, title, model_override,
                        compacted_summary, compacted_until_seq, compacted_token_estimate,
                        created_at, updated_at
                 FROM threads WHERE id = ?1",
                params![thread_id],
                row_to_thread,
            )
            .context("failed to reload thread after compaction")
        })
    }

    /// Async wrapper for `update_thread_compaction`.
    pub async fn update_thread_compaction_async(
        &self,
        thread_id: String,
        summary: String,
        compacted_until_seq: i64,
        token_estimate: i64,
        dynamic_secrets: Vec<String>,
    ) -> anyhow::Result<Thread> {
        let db = self.clone();
        tokio::task::spawn_blocking(move || {
            let refs: Vec<&str> = dynamic_secrets.iter().map(String::as_str).collect();
            db.update_thread_compaction(
                &thread_id,
                &summary,
                compacted_until_seq,
                token_estimate,
                &refs,
            )
        })
        .await
        .context("update_thread_compaction blocking task failed")?
    }

    /// Update a thread's display title and refresh `updated_at`.
    pub fn update_thread_title(&self, thread_id: &str, title: &str) -> anyhow::Result<bool> {
        let now = now_epoch_ms();
        self.with_conn(|conn| {
            let affected = conn.execute(
                "UPDATE threads SET title = ?2, updated_at = ?3 WHERE id = ?1",
                params![thread_id, title, now],
            )?;
            Ok(affected > 0)
        })
    }

    /// Update a thread's optional per-thread model override and refresh `updated_at`.
    pub fn update_thread_model_override(
        &self,
        thread_id: &str,
        model_override: Option<&str>,
    ) -> anyhow::Result<bool> {
        let now = now_epoch_ms();
        self.with_conn(|conn| {
            let affected = conn.execute(
                "UPDATE threads SET model_override = ?2, updated_at = ?3 WHERE id = ?1",
                params![thread_id, model_override, now],
            )?;
            Ok(affected > 0)
        })
    }

    /// Delete a thread (cascades to `messages` and `attachments`, sets `command_logs.thread_id = NULL`).
    pub fn delete_thread(&self, thread_id: &str) -> anyhow::Result<bool> {
        self.with_conn(|conn| {
            let affected = conn.execute("DELETE FROM threads WHERE id = ?1", params![thread_id])?;
            Ok(affected > 0)
        })
    }

    /// Append a message to a thread inside a `BEGIN IMMEDIATE` transaction for monotonic
    /// `seq` allocation. Scrubs `content`, `thinking`, and `tool_calls_json` before persistence.
    pub fn append_message(
        &self,
        input: NewMessage,
        dynamic_secrets: &[&str],
    ) -> anyhow::Result<Message> {
        let id = new_uuid();
        let created_at = now_epoch_ms();

        let scrubbed_content = scrub_with_secrets(&input.content, dynamic_secrets);
        let scrubbed_thinking =
            scrub_opt_with_secrets(input.thinking.as_deref(), dynamic_secrets);
        let scrubbed_tool_calls =
            scrub_opt_with_secrets(input.tool_calls_json.as_deref(), dynamic_secrets);

        self.with_conn(|conn| {
            let tx = conn
                .transaction_with_behavior(TransactionBehavior::Immediate)
                .context("failed to begin immediate transaction for message append")?;

            let next_seq: i64 = tx.query_row(
                "SELECT COALESCE(MAX(seq), 0) + 1 FROM messages WHERE thread_id = ?1",
                params![input.thread_id],
                |row| row.get(0),
            )?;

            tx.execute(
                "INSERT INTO messages (
                    id, thread_id, seq, role, content, thinking,
                    tool_calls_json, tool_name, tool_call_id, token_estimate, created_at
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
                params![
                    id,
                    input.thread_id,
                    next_seq,
                    input.role.as_str(),
                    scrubbed_content,
                    scrubbed_thinking,
                    scrubbed_tool_calls,
                    input.tool_name,
                    input.tool_call_id,
                    input.token_estimate,
                    created_at,
                ],
            )
            .context("failed to insert message")?;

            tx.execute(
                "UPDATE threads SET updated_at = ?2 WHERE id = ?1",
                params![input.thread_id, created_at],
            )?;

            tx.commit().context("failed to commit message append")?;

            Ok(Message {
                id,
                thread_id: input.thread_id,
                seq: next_seq,
                role: input.role,
                content: scrubbed_content,
                thinking: scrubbed_thinking,
                tool_calls_json: scrubbed_tool_calls,
                tool_name: input.tool_name,
                tool_call_id: input.tool_call_id,
                token_estimate: input.token_estimate,
                created_at,
            })
        })
    }

    /// Async wrapper for `append_message` running via `tokio::task::spawn_blocking`.
    pub async fn append_message_async(
        &self,
        input: NewMessage,
        dynamic_secrets: Vec<String>,
    ) -> anyhow::Result<Message> {
        let db = self.clone();
        tokio::task::spawn_blocking(move || {
            let refs: Vec<&str> = dynamic_secrets.iter().map(String::as_str).collect();
            db.append_message(input, &refs)
        })
        .await
        .context("append_message blocking task failed")?
    }

    /// Fetch a single message by ID.
    pub fn get_message(&self, id: &str) -> anyhow::Result<Option<Message>> {
        self.with_conn(|conn| {
            conn.query_row(
                "SELECT id, thread_id, seq, role, content, thinking,
                        tool_calls_json, tool_name, tool_call_id, token_estimate, created_at
                 FROM messages WHERE id = ?1",
                params![id],
                row_to_message,
            )
            .optional()
            .context("failed to fetch message")
        })
    }

    /// List all messages in a thread ordered by `seq ASC`.
    pub fn list_messages(&self, thread_id: &str) -> anyhow::Result<Vec<Message>> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, thread_id, seq, role, content, thinking,
                        tool_calls_json, tool_name, tool_call_id, token_estimate, created_at
                 FROM messages
                 WHERE thread_id = ?1
                 ORDER BY seq ASC",
            )?;
            let rows = stmt
                .query_map(params![thread_id], row_to_message)?
                .collect::<Result<Vec<_>, _>>()?;
            Ok(rows)
        })
    }

    /// Delete a message by ID (cascades to `attachments`, sets `command_logs.message_id = NULL`).
    pub fn delete_message(&self, message_id: &str) -> anyhow::Result<bool> {
        self.with_conn(|conn| {
            let affected =
                conn.execute("DELETE FROM messages WHERE id = ?1", params![message_id])?;
            Ok(affected > 0)
        })
    }
}

fn row_to_thread(row: &Row<'_>) -> rusqlite::Result<Thread> {
    Ok(Thread {
        id: row.get(0)?,
        profile_id: row.get(1)?,
        title: row.get(2)?,
        model_override: row.get(3)?,
        compacted_summary: row.get(4)?,
        compacted_until_seq: row.get(5)?,
        compacted_token_estimate: row.get(6)?,
        created_at: row.get(7)?,
        updated_at: row.get(8)?,
    })
}

fn row_to_message(row: &Row<'_>) -> rusqlite::Result<Message> {
    let role_str: String = row.get(3)?;
    let role = MessageRole::from_str(&role_str).map_err(|e| {
        rusqlite::Error::FromSqlConversionFailure(3, rusqlite::types::Type::Text, e.into())
    })?;

    Ok(Message {
        id: row.get(0)?,
        thread_id: row.get(1)?,
        seq: row.get(2)?,
        role,
        content: row.get(4)?,
        thinking: row.get(5)?,
        tool_calls_json: row.get(6)?,
        tool_name: row.get(7)?,
        tool_call_id: row.get(8)?,
        token_estimate: row.get(9)?,
        created_at: row.get(10)?,
    })
}
