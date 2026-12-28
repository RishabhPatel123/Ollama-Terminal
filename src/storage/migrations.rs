use anyhow::Context;
use rusqlite::{Connection, TransactionBehavior};

pub const CURRENT_SCHEMA_VERSION: u32 = 2;

const V1_SCHEMA_SQL: &str = r#"
CREATE TABLE profiles (
    id                  TEXT PRIMARY KEY,              -- UUID v4
    name                TEXT NOT NULL UNIQUE,
    base_url            TEXT NOT NULL,                 -- Editable rotating trycloudflare.com URL
    auth_bearer_token   TEXT,                          -- Optional Bearer token (never logged to command_logs/chat)
    custom_headers_json TEXT NOT NULL DEFAULT '{}',    -- JSON map<string,string>
    default_model       TEXT NOT NULL DEFAULT '',
    safety_mode         TEXT NOT NULL DEFAULT 'Review' CHECK (safety_mode IN ('Review', 'Auto', 'Turbo')),
    system_prompt       TEXT NOT NULL DEFAULT '',
    ollama_options_json TEXT NOT NULL DEFAULT '{}',    -- Serialized OllamaClientSettings
    device_slices_json  TEXT NOT NULL DEFAULT '{}',    -- Serialized DeviceSliceConfig
    created_at          INTEGER NOT NULL,              -- Unix epoch ms
    updated_at          INTEGER NOT NULL
);

CREATE TABLE threads (
    id              TEXT PRIMARY KEY,                  -- UUID v4
    profile_id      TEXT NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
    title           TEXT NOT NULL,
    model_override  TEXT,
    created_at      INTEGER NOT NULL,
    updated_at      INTEGER NOT NULL
);
CREATE INDEX idx_threads_profile_updated ON threads(profile_id, updated_at DESC);

CREATE TABLE messages (
    id              TEXT PRIMARY KEY,                  -- UUID v4
    thread_id       TEXT NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
    seq             INTEGER NOT NULL,                  -- Monotonic per-thread sequence (1, 2, 3...)
    role            TEXT NOT NULL CHECK (role IN ('system', 'user', 'assistant', 'tool')),
    content         TEXT NOT NULL DEFAULT '',          -- Secret-scrubbed text
    thinking        TEXT,                              -- Secret-scrubbed model thinking trace
    tool_calls_json TEXT,                              -- Secret-scrubbed JSON array of ToolCall (for assistant role)
    tool_name       TEXT,                              -- Tool name (for tool role)
    tool_call_id    TEXT,                              -- Correlating ID if provided
    token_estimate  INTEGER NOT NULL DEFAULT 0,
    created_at      INTEGER NOT NULL,
    UNIQUE(thread_id, seq)
);
CREATE INDEX idx_messages_thread_seq ON messages(thread_id, seq ASC);

-- Content-addressed external vision attachments (blobs stored under <data_dir>/attachments/<sha256[0..2]>/<sha256>.<ext>)
CREATE TABLE attachments (
    id              TEXT PRIMARY KEY,                  -- UUID v4
    message_id      TEXT REFERENCES messages(id) ON DELETE CASCADE,
    sha256          TEXT NOT NULL,
    mime_type       TEXT NOT NULL,                     -- 'image/jpeg' | 'image/png' | 'image/webp'
    original_name   TEXT NOT NULL,
    width           INTEGER NOT NULL,
    height          INTEGER NOT NULL,
    byte_size       INTEGER NOT NULL,
    rel_path        TEXT NOT NULL,
    created_at      INTEGER NOT NULL
);
CREATE INDEX idx_attachments_message ON attachments(message_id);
CREATE INDEX idx_attachments_sha256 ON attachments(sha256);

-- Immutable correlated command execution audit logs
CREATE TABLE command_logs (
    id              TEXT PRIMARY KEY,                  -- UUID v4
    thread_id       TEXT REFERENCES threads(id) ON DELETE SET NULL,
    message_id      TEXT REFERENCES messages(id) ON DELETE SET NULL,
    channel         TEXT NOT NULL CHECK (channel IN ('ai_runner', 'interactive_pty_bridge')),
    safety_mode     TEXT NOT NULL CHECK (safety_mode IN ('Review', 'Auto', 'Turbo')),
    decision        TEXT NOT NULL CHECK (decision IN ('auto_approved', 'user_approved', 'user_edited_approved', 'rejected', 'blocked_catastrophic')),
    command         TEXT NOT NULL,                     -- Secret-scrubbed command string
    cwd             TEXT NOT NULL,
    exit_code       INTEGER,
    timed_out       INTEGER NOT NULL DEFAULT 0 CHECK (timed_out IN (0, 1)),
    duration_ms     INTEGER NOT NULL DEFAULT 0,
    stdout_excerpt  TEXT NOT NULL DEFAULT '',          -- Secret-scrubbed, ANSI-stripped, bounded
    stderr_excerpt  TEXT NOT NULL DEFAULT '',          -- Secret-scrubbed, ANSI-stripped, bounded
    created_at      INTEGER NOT NULL
);
CREATE INDEX idx_command_logs_thread ON command_logs(thread_id, created_at DESC);
CREATE INDEX idx_command_logs_created ON command_logs(created_at DESC);

-- Immutability triggers on command_logs: block DELETE and block UPDATE except ON DELETE SET NULL on thread_id/message_id
CREATE TRIGGER command_logs_no_delete BEFORE DELETE ON command_logs BEGIN
    SELECT RAISE(ABORT, 'command_logs is immutable: DELETE is prohibited');
END;

CREATE TRIGGER command_logs_no_update BEFORE UPDATE ON command_logs
WHEN NOT (
    -- Allow ONLY FK ON DELETE SET NULL transitions for thread_id / message_id
    ((NEW.thread_id IS NULL AND OLD.thread_id IS NOT NULL) OR (NEW.thread_id IS OLD.thread_id))
    AND ((NEW.message_id IS NULL AND OLD.message_id IS NOT NULL) OR (NEW.message_id IS OLD.message_id))
    AND NEW.id = OLD.id
    AND NEW.channel = OLD.channel
    AND NEW.safety_mode = OLD.safety_mode
    AND NEW.decision = OLD.decision
    AND NEW.command = OLD.command
    AND NEW.cwd = OLD.cwd
    AND NEW.exit_code IS OLD.exit_code
    AND NEW.timed_out = OLD.timed_out
    AND NEW.duration_ms = OLD.duration_ms
    AND NEW.stdout_excerpt = OLD.stdout_excerpt
    AND NEW.stderr_excerpt = OLD.stderr_excerpt
    AND NEW.created_at = OLD.created_at
)
BEGIN
    SELECT RAISE(ABORT, 'command_logs is immutable: UPDATE is prohibited');
END;

-- Scoped local Markdown/text knowledge & rules storage
CREATE TABLE knowledge_entries (
    id              TEXT PRIMARY KEY,                  -- UUID v4
    title           TEXT NOT NULL,
    slug            TEXT NOT NULL UNIQUE,              -- Used for @knowledge picker (e.g., 'powershell-syntax')
    scope           TEXT NOT NULL CHECK (scope IN ('Global', 'Profile', 'OS:Windows', 'OS:Linux')),
    profile_id      TEXT REFERENCES profiles(id) ON DELETE CASCADE, -- Non-null when scope = 'Profile'
    mode            TEXT NOT NULL CHECK (mode IN ('always_on', 'on_demand')),
    tags            TEXT NOT NULL DEFAULT '',
    content         TEXT NOT NULL,
    token_estimate  INTEGER NOT NULL DEFAULT 0,
    enabled         INTEGER NOT NULL DEFAULT 1 CHECK (enabled IN (0, 1)),
    created_at      INTEGER NOT NULL,
    updated_at      INTEGER NOT NULL,
    CHECK ((scope = 'Profile' AND profile_id IS NOT NULL) OR (scope <> 'Profile'))
);
CREATE INDEX idx_knowledge_scope_mode ON knowledge_entries(scope, mode, enabled);

-- FTS5 virtual table + external content triggers
CREATE VIRTUAL TABLE knowledge_fts USING fts5(
    title,
    slug,
    tags,
    content,
    content='knowledge_entries',
    content_rowid='rowid',
    tokenize='porter unicode61'
);

CREATE TRIGGER knowledge_ai AFTER INSERT ON knowledge_entries BEGIN
    INSERT INTO knowledge_fts(rowid, title, slug, tags, content)
    VALUES (new.rowid, new.title, new.slug, new.tags, new.content);
END;

CREATE TRIGGER knowledge_ad AFTER DELETE ON knowledge_entries BEGIN
    INSERT INTO knowledge_fts(knowledge_fts, rowid, title, slug, tags, content)
    VALUES ('delete', old.rowid, old.title, old.slug, old.tags, old.content);
END;

CREATE TRIGGER knowledge_au AFTER UPDATE ON knowledge_entries BEGIN
    INSERT INTO knowledge_fts(knowledge_fts, rowid, title, slug, tags, content)
    VALUES ('delete', old.rowid, old.title, old.slug, old.tags, old.content);
    INSERT INTO knowledge_fts(rowid, title, slug, tags, content)
    VALUES (new.rowid, new.title, new.slug, new.tags, new.content);
END;
"#;

/// Read the current `PRAGMA user_version`.
pub fn user_version(conn: &Connection) -> rusqlite::Result<u32> {
    conn.query_row("PRAGMA user_version;", [], |row| row.get(0))
}

/// Apply all pending transactional migrations in order.
pub fn run_migrations(conn: &mut Connection) -> anyhow::Result<()> {
    let current = user_version(conn).context("failed to read PRAGMA user_version")?;

    if current < 1 {
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .context("failed to start v1 migration transaction")?;
        tx.execute_batch(V1_SCHEMA_SQL)
            .context("failed to execute v1 schema DDL")?;
        tx.pragma_update(None, "user_version", 1u32)
            .context("failed to update PRAGMA user_version = 1")?;
        tx.commit().context("failed to commit v1 migration")?;
    }

    if current < 2 {
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .context("failed to start v2 migration transaction")?;
        tx.execute_batch(
            r#"
            ALTER TABLE threads ADD COLUMN compacted_summary TEXT;
            ALTER TABLE threads ADD COLUMN compacted_until_seq INTEGER NOT NULL DEFAULT 0;
            ALTER TABLE threads ADD COLUMN compacted_token_estimate INTEGER NOT NULL DEFAULT 0;
            "#,
        )
        .context("failed to execute v2 migration DDL")?;
        tx.pragma_update(None, "user_version", 2u32)
            .context("failed to update PRAGMA user_version = 2")?;
        tx.commit().context("failed to commit v2 migration")?;
    }

    Ok(())
}
