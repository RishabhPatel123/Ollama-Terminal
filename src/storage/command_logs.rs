use std::str::FromStr;

use anyhow::Context;
use rusqlite::{params, params_from_iter, types::Value, OptionalExtension, Row};

use crate::redaction::scrub_with_secrets;
use crate::storage::models::{
    CommandChannel, CommandDecision, CommandLog, CommandLogFilter, NewCommandLog, SafetyMode,
};
use crate::storage::{new_uuid, now_epoch_ms, Database};

impl Database {
    /// Append an immutable command execution audit log row.
    ///
    /// `command`, `stdout_excerpt`, and `stderr_excerpt` are scrubbed via
    /// `redaction::scrub_with_secrets` before SQLite insertion.
    pub fn append_command_log(
        &self,
        entry: NewCommandLog,
        dynamic_secrets: &[&str],
    ) -> anyhow::Result<CommandLog> {
        let id = new_uuid();
        let created_at = now_epoch_ms();
        let scrubbed_command = scrub_with_secrets(&entry.command, dynamic_secrets);
        let scrubbed_stdout = scrub_with_secrets(&entry.stdout_excerpt, dynamic_secrets);
        let scrubbed_stderr = scrub_with_secrets(&entry.stderr_excerpt, dynamic_secrets);
        let timed_out_int: i64 = if entry.timed_out { 1 } else { 0 };

        self.with_conn(|conn| {
            conn.execute(
                "INSERT INTO command_logs (
                    id, thread_id, message_id, channel, safety_mode, decision,
                    command, cwd, exit_code, timed_out, duration_ms,
                    stdout_excerpt, stderr_excerpt, created_at
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
                params![
                    id,
                    entry.thread_id,
                    entry.message_id,
                    entry.channel.as_str(),
                    entry.safety_mode.as_str(),
                    entry.decision.as_str(),
                    scrubbed_command,
                    entry.cwd,
                    entry.exit_code,
                    timed_out_int,
                    entry.duration_ms,
                    scrubbed_stdout,
                    scrubbed_stderr,
                    created_at,
                ],
            )
            .context("failed to insert command_log")?;

            Ok(CommandLog {
                id,
                thread_id: entry.thread_id,
                message_id: entry.message_id,
                channel: entry.channel,
                safety_mode: entry.safety_mode,
                decision: entry.decision,
                command: scrubbed_command,
                cwd: entry.cwd,
                exit_code: entry.exit_code,
                timed_out: entry.timed_out,
                duration_ms: entry.duration_ms,
                stdout_excerpt: scrubbed_stdout,
                stderr_excerpt: scrubbed_stderr,
                created_at,
            })
        })
    }

    /// Async wrapper for `append_command_log` running via `tokio::task::spawn_blocking`.
    pub async fn append_command_log_async(
        &self,
        entry: NewCommandLog,
        dynamic_secrets: Vec<String>,
    ) -> anyhow::Result<CommandLog> {
        let db = self.clone();
        tokio::task::spawn_blocking(move || {
            let refs: Vec<&str> = dynamic_secrets.iter().map(String::as_str).collect();
            db.append_command_log(entry, &refs)
        })
        .await
        .context("append_command_log blocking task failed")?
    }

    /// Fetch a single command log entry by ID.
    pub fn get_command_log(&self, id: &str) -> anyhow::Result<Option<CommandLog>> {
        self.with_conn(|conn| {
            conn.query_row(
                "SELECT id, thread_id, message_id, channel, safety_mode, decision,
                        command, cwd, exit_code, timed_out, duration_ms,
                        stdout_excerpt, stderr_excerpt, created_at
                 FROM command_logs WHERE id = ?1",
                params![id],
                row_to_command_log,
            )
            .optional()
            .context("failed to fetch command_log")
        })
    }

    /// Query command logs with optional filters, ordered newest first.
    pub fn query_command_logs(&self, filter: &CommandLogFilter) -> anyhow::Result<Vec<CommandLog>> {
        let mut sql = String::from(
            "SELECT id, thread_id, message_id, channel, safety_mode, decision,
                    command, cwd, exit_code, timed_out, duration_ms,
                    stdout_excerpt, stderr_excerpt, created_at
             FROM command_logs
             WHERE 1 = 1",
        );
        let mut bind_values: Vec<Value> = Vec::new();

        if let Some(ref thread_id) = filter.thread_id {
            bind_values.push(Value::Text(thread_id.clone()));
            sql.push_str(&format!(" AND thread_id = ?{}", bind_values.len()));
        }
        if let Some(channel) = filter.channel {
            bind_values.push(Value::Text(channel.as_str().to_string()));
            sql.push_str(&format!(" AND channel = ?{}", bind_values.len()));
        }
        if let Some(decision) = filter.decision {
            bind_values.push(Value::Text(decision.as_str().to_string()));
            sql.push_str(&format!(" AND decision = ?{}", bind_values.len()));
        }
        if let Some(ref search) = filter.search_text {
            let trimmed = search.trim();
            if !trimmed.is_empty() {
                let pattern = format!("%{}%", escape_like(trimmed));
                bind_values.push(Value::Text(pattern));
                let idx = bind_values.len();
                sql.push_str(&format!(
                    " AND (command LIKE ?{idx} ESCAPE '\\' OR stdout_excerpt LIKE ?{idx} ESCAPE '\\' OR stderr_excerpt LIKE ?{idx} ESCAPE '\\')"
                ));
            }
        }

        sql.push_str(" ORDER BY created_at DESC, rowid DESC");

        let limit = filter.limit.unwrap_or(200).min(1000) as i64;
        bind_values.push(Value::Integer(limit));
        sql.push_str(&format!(" LIMIT ?{}", bind_values.len()));

        if let Some(offset) = filter.offset {
            bind_values.push(Value::Integer(offset as i64));
            sql.push_str(&format!(" OFFSET ?{}", bind_values.len()));
        }

        self.with_conn(|conn| {
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt
                .query_map(params_from_iter(bind_values), row_to_command_log)?
                .collect::<Result<Vec<_>, _>>()?;
            Ok(rows)
        })
    }
}

fn escape_like(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '\\' | '%' | '_' => {
                out.push('\\');
                out.push(ch);
            }
            c => out.push(c),
        }
    }
    out
}

fn row_to_command_log(row: &Row<'_>) -> rusqlite::Result<CommandLog> {
    let channel_str: String = row.get(3)?;
    let channel = CommandChannel::from_str(&channel_str).map_err(|e| {
        rusqlite::Error::FromSqlConversionFailure(3, rusqlite::types::Type::Text, e.into())
    })?;

    let safety_str: String = row.get(4)?;
    let safety_mode = SafetyMode::from_str(&safety_str).map_err(|e| {
        rusqlite::Error::FromSqlConversionFailure(4, rusqlite::types::Type::Text, e.into())
    })?;

    let decision_str: String = row.get(5)?;
    let decision = CommandDecision::from_str(&decision_str).map_err(|e| {
        rusqlite::Error::FromSqlConversionFailure(5, rusqlite::types::Type::Text, e.into())
    })?;

    let timed_out_int: i64 = row.get(9)?;

    Ok(CommandLog {
        id: row.get(0)?,
        thread_id: row.get(1)?,
        message_id: row.get(2)?,
        channel,
        safety_mode,
        decision,
        command: row.get(6)?,
        cwd: row.get(7)?,
        exit_code: row.get(8)?,
        timed_out: timed_out_int != 0,
        duration_ms: row.get(10)?,
        stdout_excerpt: row.get(11)?,
        stderr_excerpt: row.get(12)?,
        created_at: row.get(13)?,
    })
}
