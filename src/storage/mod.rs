pub mod command_logs;
pub mod knowledge;
pub mod migrations;
pub mod models;
pub mod profiles;
pub mod threads;

use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, Context};
use chrono::Utc;
use rusqlite::{params, Connection, OptionalExtension};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use self::models::{Attachment, NewAttachment};

/// Shared SQLite persistence handle + content-addressed attachment store.
#[derive(Clone, Debug)]
pub struct Database {
    conn: Arc<Mutex<Connection>>,
    attachment_lock: Arc<Mutex<()>>,
    attachments_dir: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredBlob {
    pub sha256: String,
    pub rel_path: String,
    pub abs_path: PathBuf,
    pub byte_size: i64,
}

pub(crate) fn now_epoch_ms() -> i64 {
    Utc::now().timestamp_millis()
}

pub(crate) fn new_uuid() -> String {
    Uuid::new_v4().to_string()
}

impl Database {
    /// Open or create a file-backed SQLite database at `db_path` and initialize
    /// `attachments_dir` for content-addressed image storage.
    pub fn open(
        db_path: impl AsRef<Path>,
        attachments_dir: impl AsRef<Path>,
    ) -> anyhow::Result<Self> {
        let db_path = db_path.as_ref();
        let attachments_dir = attachments_dir.as_ref().to_path_buf();

        if let Some(parent) = db_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).with_context(|| {
                    format!("failed to create database directory {}", parent.display())
                })?;
            }
        }
        std::fs::create_dir_all(&attachments_dir).with_context(|| {
            format!(
                "failed to create attachments directory {}",
                attachments_dir.display()
            )
        })?;

        let mut conn = Connection::open(db_path)
            .with_context(|| format!("failed to open SQLite database {}", db_path.display()))?;
        configure_connection(&mut conn, true)?;
        migrations::run_migrations(&mut conn)?;

        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
            attachment_lock: Arc::new(Mutex::new(())),
            attachments_dir,
        })
    }

    /// Open an in-memory SQLite database (useful for isolated tests).
    pub fn open_in_memory(attachments_dir: impl AsRef<Path>) -> anyhow::Result<Self> {
        let attachments_dir = attachments_dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&attachments_dir).with_context(|| {
            format!(
                "failed to create attachments directory {}",
                attachments_dir.display()
            )
        })?;

        let mut conn = Connection::open_in_memory().context("failed to open in-memory SQLite")?;
        configure_connection(&mut conn, false)?;
        migrations::run_migrations(&mut conn)?;

        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
            attachment_lock: Arc::new(Mutex::new(())),
            attachments_dir,
        })
    }

    /// Root directory where content-addressed attachment blobs are stored.
    pub fn attachments_dir(&self) -> &Path {
        &self.attachments_dir
    }

    /// Resolve an attachment `rel_path` (`<sha256[0..2]>/<sha256>.<ext>`) to an absolute path.
    pub fn attachment_abs_path(&self, rel_path: &str) -> PathBuf {
        self.attachments_dir.join(rel_path)
    }

    /// Execute a synchronous closure with exclusive access to the SQLite connection.
    pub fn with_conn<F, T>(&self, f: F) -> anyhow::Result<T>
    where
        F: FnOnce(&mut Connection) -> anyhow::Result<T>,
    {
        let mut guard = self
            .conn
            .lock()
            .map_err(|_| anyhow!("SQLite connection mutex poisoned"))?;
        f(&mut guard)
    }

    /// Execute a database operation off the async executor via `tokio::task::spawn_blocking`.
    pub async fn with_conn_async<F, T>(&self, f: F) -> anyhow::Result<T>
    where
        F: FnOnce(&mut Connection) -> anyhow::Result<T> + Send + 'static,
        T: Send + 'static,
    {
        let db = self.clone();
        tokio::task::spawn_blocking(move || db.with_conn(f))
            .await
            .context("SQLite blocking task panicked or was cancelled")?
    }

    /// Read current `PRAGMA user_version`.
    pub fn schema_version(&self) -> anyhow::Result<u32> {
        self.with_conn(|conn| Ok(migrations::user_version(conn)?))
    }

    /// Store raw attachment bytes in the content-addressed SHA-256 blob store atomically.
    ///
    /// Layout: `<attachments_dir>/<sha256[0..2]>/<sha256>.<ext>`.
    /// Deduplicates identical content without rewriting existing blobs.
    pub fn store_attachment_blob(&self, bytes: &[u8], ext: &str) -> anyhow::Result<StoredBlob> {
        let clean_ext = sanitize_extension(ext);
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        let sha256 = hex::encode(hasher.finalize());
        let prefix = &sha256[0..2];

        let rel_path = format!("{prefix}/{sha256}.{clean_ext}");
        let shard_dir = self.attachments_dir.join(prefix);
        std::fs::create_dir_all(&shard_dir).with_context(|| {
            format!("failed to create attachment shard {}", shard_dir.display())
        })?;
        let abs_path = shard_dir.join(format!("{sha256}.{clean_ext}"));

        if !abs_path.exists() {
            let tmp_name = format!(".tmp-{}-{}", sha256, new_uuid());
            let tmp_path = shard_dir.join(tmp_name);
            {
                let mut file = std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&tmp_path)
                    .with_context(|| {
                        format!("failed to create temp attachment {}", tmp_path.display())
                    })?;
                file.write_all(bytes)?;
                file.sync_all()?;
            }

            if let Err(err) = std::fs::rename(&tmp_path, &abs_path) {
                let _ = std::fs::remove_file(&tmp_path);
                if !abs_path.exists() {
                    return Err(err).with_context(|| {
                        format!(
                            "failed to atomically move attachment blob into {}",
                            abs_path.display()
                        )
                    });
                }
            }
        }

        Ok(StoredBlob {
            sha256,
            rel_path,
            abs_path,
            byte_size: bytes.len() as i64,
        })
    }

    /// Persist a content-addressed attachment blob and insert its metadata row into `attachments`.
    ///
    /// Serialized with `gc_unreferenced_blobs` via `attachment_lock` so GC cannot delete
    /// a newly written blob before its metadata row is committed.
    pub fn save_attachment(
        &self,
        input: NewAttachment,
        bytes: &[u8],
    ) -> anyhow::Result<Attachment> {
        let _gc_guard = self
            .attachment_lock
            .lock()
            .map_err(|_| anyhow!("attachment GC mutex poisoned"))?;
        let blob = self.store_attachment_blob(bytes, &input.ext)?;
        let id = new_uuid();
        let created_at = now_epoch_ms();

        self.with_conn(|conn| {
            conn.execute(
                "INSERT INTO attachments (
                    id, message_id, sha256, mime_type, original_name,
                    width, height, byte_size, rel_path, created_at
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                params![
                    id,
                    input.message_id,
                    blob.sha256,
                    input.mime_type,
                    input.original_name,
                    input.width,
                    input.height,
                    blob.byte_size,
                    blob.rel_path,
                    created_at,
                ],
            )
            .context("failed to insert attachment row")?;

            Ok(Attachment {
                id,
                message_id: input.message_id,
                sha256: blob.sha256,
                mime_type: input.mime_type,
                original_name: input.original_name,
                width: input.width,
                height: input.height,
                byte_size: blob.byte_size,
                rel_path: blob.rel_path,
                created_at,
            })
        })
    }

    /// Fetch a single attachment by ID.
    pub fn get_attachment(&self, id: &str) -> anyhow::Result<Option<Attachment>> {
        self.with_conn(|conn| {
            conn.query_row(
                "SELECT id, message_id, sha256, mime_type, original_name,
                        width, height, byte_size, rel_path, created_at
                 FROM attachments WHERE id = ?1",
                params![id],
                row_to_attachment,
            )
            .optional()
            .context("failed to query attachment")
        })
    }

    /// List attachments linked to a message.
    pub fn list_attachments_for_message(
        &self,
        message_id: &str,
    ) -> anyhow::Result<Vec<Attachment>> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, message_id, sha256, mime_type, original_name,
                        width, height, byte_size, rel_path, created_at
                 FROM attachments
                 WHERE message_id = ?1
                 ORDER BY created_at ASC",
            )?;
            let rows = stmt
                .query_map(params![message_id], row_to_attachment)?
                .collect::<Result<Vec<_>, _>>()?;
            Ok(rows)
        })
    }

    /// Delete an attachment row by ID (does not immediately delete shared blobs; call `gc_unreferenced_blobs`).
    pub fn delete_attachment(&self, id: &str) -> anyhow::Result<bool> {
        self.with_conn(|conn| {
            let affected = conn.execute("DELETE FROM attachments WHERE id = ?1", params![id])?;
            Ok(affected > 0)
        })
    }

    /// Garbage-collect unreferenced attachment blob files whose `sha256` no longer appears
    /// in the `attachments` table. Returns the number of deleted blob files.
    ///
    /// Serialized with `save_attachment` via `attachment_lock` to avoid racing against
    /// concurrent attachment writes.
    pub fn gc_unreferenced_blobs(&self) -> anyhow::Result<usize> {
        let _gc_guard = self
            .attachment_lock
            .lock()
            .map_err(|_| anyhow!("attachment GC mutex poisoned"))?;

        let referenced: HashSet<String> = self.with_conn(|conn| {
            let mut stmt = conn.prepare("SELECT DISTINCT sha256 FROM attachments")?;
            let rows = stmt
                .query_map([], |row| row.get::<_, String>(0))?
                .collect::<Result<HashSet<_>, _>>()?;
            Ok(rows)
        })?;

        let mut deleted = 0usize;
        if !self.attachments_dir.exists() {
            return Ok(0);
        }

        for shard_entry in std::fs::read_dir(&self.attachments_dir)? {
            let shard_entry = shard_entry?;
            let shard_path = shard_entry.path();
            if !shard_path.is_dir() {
                continue;
            }

            for file_entry in std::fs::read_dir(&shard_path)? {
                let file_entry = file_entry?;
                let file_path = file_entry.path();
                if !file_path.is_file() {
                    continue;
                }
                let Some(file_name) = file_path.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                if file_name.starts_with(".tmp-") {
                    continue;
                }
                let stem = file_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("");
                if !referenced.contains(stem) {
                    if std::fs::remove_file(&file_path).is_ok() {
                        deleted += 1;
                    }
                }
            }

            if std::fs::read_dir(&shard_path)?.next().is_none() {
                let _ = std::fs::remove_dir(&shard_path);
            }
        }

        Ok(deleted)
    }

    /// Async wrapper for `gc_unreferenced_blobs`.
    pub async fn gc_unreferenced_blobs_async(&self) -> anyhow::Result<usize> {
        let db = self.clone();
        tokio::task::spawn_blocking(move || db.gc_unreferenced_blobs())
            .await
            .context("attachment GC task failed")?
    }
}

fn configure_connection(conn: &mut Connection, enable_wal: bool) -> anyhow::Result<()> {
    conn.execute_batch("PRAGMA foreign_keys = ON;\nPRAGMA recursive_triggers = ON;")
        .context("failed to enable SQLite foreign_keys / recursive_triggers")?;
    if enable_wal {
        let _: String = conn
            .query_row("PRAGMA journal_mode = WAL;", [], |row| row.get(0))
            .context("failed to set PRAGMA journal_mode = WAL")?;
    }
    conn.execute_batch(
        "PRAGMA synchronous = NORMAL;\nPRAGMA busy_timeout = 5000;",
    )
    .context("failed to set SQLite synchronous / busy_timeout")?;
    Ok(())
}

fn sanitize_extension(ext: &str) -> String {
    let cleaned: String = ext
        .trim()
        .trim_start_matches('.')
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if cleaned.is_empty() {
        "bin".to_string()
    } else {
        cleaned
    }
}

fn row_to_attachment(row: &rusqlite::Row<'_>) -> rusqlite::Result<Attachment> {
    Ok(Attachment {
        id: row.get(0)?,
        message_id: row.get(1)?,
        sha256: row.get(2)?,
        mime_type: row.get(3)?,
        original_name: row.get(4)?,
        width: row.get(5)?,
        height: row.get(6)?,
        byte_size: row.get(7)?,
        rel_path: row.get(8)?,
        created_at: row.get(9)?,
    })
}
