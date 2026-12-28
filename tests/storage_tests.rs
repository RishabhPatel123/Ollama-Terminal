use ollama_term_agent::redaction::{
    scrub, scrub_with_secrets, REDACTED_MARKER, REDACTED_PRIVATE_KEY_MARKER,
    REDACTED_SECRET_MARKER,
};
use ollama_term_agent::storage::knowledge::estimate_tokens;
use ollama_term_agent::storage::models::{
    CommandChannel, CommandDecision, CommandLogFilter, KnowledgeMode, KnowledgeScope, MessageRole,
    NewAttachment, NewCommandLog, NewKnowledgeEntry, NewMessage, NewProfile, SafetyMode,
    UpdateKnowledgeEntry,
};
use ollama_term_agent::storage::Database;
use tempfile::TempDir;

fn open_test_db() -> (TempDir, Database) {
    let dir = tempfile::tempdir().expect("create tempdir");
    let db_path = dir.path().join("agent.db");
    let attachments_dir = dir.path().join("attachments");
    let db = Database::open(&db_path, &attachments_dir).expect("open Database");
    (dir, db)
}

#[test]
fn test_migrations_user_version_and_idempotent_reopen() {
    let dir = tempfile::tempdir().expect("create tempdir");
    let db_path = dir.path().join("agent.db");
    let attachments_dir = dir.path().join("attachments");

    {
        let db = Database::open(&db_path, &attachments_dir).expect("first open");
        assert_eq!(db.schema_version().expect("schema_version"), 2);

        db.with_conn(|conn| {
            let fk: i64 = conn.query_row("PRAGMA foreign_keys;", [], |r| r.get(0))?;
            let jm: String = conn.query_row("PRAGMA journal_mode;", [], |r| r.get(0))?;
            let bt: i64 = conn.query_row("PRAGMA busy_timeout;", [], |r| r.get(0))?;
            assert_eq!(fk, 1);
            assert_eq!(jm.to_ascii_lowercase(), "wal");
            assert_eq!(bt, 5000);
            Ok(())
        })
        .expect("check pragmas");

        let prof = db.ensure_default_profile().expect("bootstrap default profile");
        assert_eq!(prof.name, "Default");
    }

    // Re-opening existing DB must remain idempotent and preserve data & user_version == 2.
    let db2 = Database::open(&db_path, &attachments_dir).expect("reopen Database");
    assert_eq!(db2.schema_version().expect("schema_version after reopen"), 2);
    let profiles = db2.list_profiles().expect("list profiles");
    assert_eq!(profiles.len(), 1);
    assert_eq!(profiles[0].name, "Default");

    // Verify thread compaction metadata persists scrubbed summary without deleting messages.
    let th = db2
        .create_thread(&profiles[0].id, "Compact Persist", None)
        .expect("create thread");
    db2.append_message(
        NewMessage {
            thread_id: th.id.clone(),
            role: MessageRole::User,
            content: "Earlier turn".into(),
            thinking: None,
            tool_calls_json: None,
            tool_name: None,
            tool_call_id: None,
            token_estimate: 5,
        },
        &[],
    )
    .expect("append msg");
    let updated = db2
        .update_thread_compaction(
            &th.id,
            "Kept facts; Bearer tok_compact_secret_1234",
            1,
            12,
            &["tok_compact_secret_1234"],
        )
        .expect("update_thread_compaction");
    assert_eq!(updated.compacted_until_seq, 1);
    assert_eq!(updated.compacted_token_estimate, 12);
    let summary = updated.compacted_summary.expect("summary");
    assert!(summary.contains("Kept facts"));
    assert!(!summary.contains("tok_compact_secret_1234"));
    assert_eq!(db2.list_messages(&th.id).expect("msgs kept").len(), 1);
}

#[tokio::test]
async fn test_profile_thread_message_crud_seq_and_cascade_delete() {
    let (_dir, db) = open_test_db();

    let mut profile = db
        .create_profile(NewProfile {
            name: "Work Cloudflare".into(),
            base_url: "https://example.trycloudflare.com".into(),
            auth_bearer_token: Some("tok_work_secret_9876".into()),
            custom_headers_json: r#"{"CF-Access-Client-Secret":"cf_secret_abcd"}"#.into(),
            default_model: "qwen3.5:9b".into(),
            safety_mode: SafetyMode::Auto,
            system_prompt: "Be concise.".into(),
            ollama_options_json: r#"{"num_ctx":16384}"#.into(),
            device_slices_json: "{}".into(),
        })
        .expect("create profile");

    assert_eq!(profile.safety_mode, SafetyMode::Auto);
    assert_eq!(
        profile.dynamic_secrets(),
        vec![
            "tok_work_secret_9876".to_string(),
            "cf_secret_abcd".to_string()
        ]
    );

    profile.base_url = "https://rotated.trycloudflare.com".into();
    let updated = db.update_profile(&profile).expect("update profile");
    assert_eq!(updated.base_url, "https://rotated.trycloudflare.com");

    let thread = db
        .create_thread(&profile.id, "Check winget", None)
        .expect("create thread");
    assert!(db
        .update_thread_title(&thread.id, "Check winget & path")
        .expect("rename thread"));

    // Concurrent async message appends via spawn_blocking + BEGIN IMMEDIATE must yield
    // strictly unique, contiguous monotonic `seq` values 1..=8.
    let mut handles = Vec::new();
    for idx in 0..8 {
        let db_clone = db.clone();
        let tid = thread.id.clone();
        handles.push(tokio::spawn(async move {
            db_clone
                .append_message_async(
                    NewMessage {
                        thread_id: tid,
                        role: if idx % 2 == 0 {
                            MessageRole::User
                        } else {
                            MessageRole::Assistant
                        },
                        content: format!("msg #{idx}"),
                        thinking: None,
                        tool_calls_json: None,
                        tool_name: None,
                        tool_call_id: None,
                        token_estimate: 10,
                    },
                    vec![],
                )
                .await
        }));
    }

    for h in handles {
        h.await.expect("join").expect("append_message_async");
    }

    let messages = db.list_messages(&thread.id).expect("list messages");
    let seqs: Vec<i64> = messages.iter().map(|m| m.seq).collect();
    assert_eq!(seqs, vec![1, 2, 3, 4, 5, 6, 7, 8]);

    // Deleting the profile cascades to threads and messages.
    assert!(db.delete_profile(&profile.id).expect("delete profile"));
    assert!(db.get_thread(&thread.id).expect("get_thread").is_none());
    assert!(db
        .list_messages(&thread.id)
        .expect("list_messages")
        .is_empty());
}

#[test]
fn test_command_logs_immutability_triggers_and_fk_set_null() {
    let (_dir, db) = open_test_db();
    let profile = db.ensure_default_profile().expect("default profile");
    let thread = db
        .create_thread(&profile.id, "Audit thread", None)
        .expect("thread");
    let msg = db
        .append_message(
            NewMessage {
                thread_id: thread.id.clone(),
                role: MessageRole::Assistant,
                content: "Running ls".into(),
                thinking: None,
                tool_calls_json: None,
                tool_name: None,
                tool_call_id: None,
                token_estimate: 5,
            },
            &[],
        )
        .expect("message");

    let log1 = db
        .append_command_log(
            NewCommandLog {
                thread_id: Some(thread.id.clone()),
                message_id: Some(msg.id.clone()),
                channel: CommandChannel::AiRunner,
                safety_mode: SafetyMode::Review,
                decision: CommandDecision::UserApproved,
                command: "git status".into(),
                cwd: "C:\\workspace".into(),
                exit_code: Some(0),
                timed_out: false,
                duration_ms: 42,
                stdout_excerpt: "nothing to commit".into(),
                stderr_excerpt: String::new(),
            },
            &[],
        )
        .expect("append command log 1");

    let _log2 = db
        .append_command_log(
            NewCommandLog {
                thread_id: Some(thread.id.clone()),
                message_id: None,
                channel: CommandChannel::InteractivePtyBridge,
                safety_mode: SafetyMode::Auto,
                decision: CommandDecision::AutoApproved,
                command: "winget list".into(),
                cwd: "C:\\workspace".into(),
                exit_code: Some(0),
                timed_out: false,
                duration_ms: 150,
                stdout_excerpt: "Rustup 1.27".into(),
                stderr_excerpt: String::new(),
            },
            &[],
        )
        .expect("append command log 2");

    // 1. Direct DELETE on command_logs MUST fail due to `command_logs_no_delete`.
    let delete_err = db
        .with_conn(|conn| {
            conn.execute("DELETE FROM command_logs WHERE id = ?1", [&log1.id])?;
            Ok(())
        })
        .unwrap_err();
    assert!(
        delete_err.to_string().contains("immutable"),
        "expected immutability error, got: {delete_err}"
    );

    // 2. Payload UPDATE on command_logs MUST fail due to `command_logs_no_update`.
    let update_err = db
        .with_conn(|conn| {
            conn.execute(
                "UPDATE command_logs SET command = 'tampered' WHERE id = ?1",
                [&log1.id],
            )?;
            Ok(())
        })
        .unwrap_err();
    assert!(
        update_err.to_string().contains("immutable"),
        "expected immutability error, got: {update_err}"
    );

    // 3. Direct manual UPDATE trying to change exit_code or stdout MUST also fail.
    let update_exit_err = db
        .with_conn(|conn| {
            conn.execute(
                "UPDATE command_logs SET exit_code = 99 WHERE id = ?1",
                [&log1.id],
            )?;
            Ok(())
        })
        .unwrap_err();
    assert!(update_exit_err.to_string().contains("immutable"));

    // 4. Deleting parent Message cleanly triggers ON DELETE SET NULL on message_id ONLY.
    assert!(db.delete_message(&msg.id).expect("delete message"));
    let after_msg_del = db
        .get_command_log(&log1.id)
        .expect("get_command_log")
        .expect("log1 preserved");
    assert_eq!(after_msg_del.message_id, None);
    assert_eq!(after_msg_del.thread_id.as_deref(), Some(thread.id.as_str()));

    // 5. Deleting parent Thread cleanly triggers ON DELETE SET NULL on thread_id while preserving log.
    assert!(db.delete_thread(&thread.id).expect("delete thread"));
    let after_thread_del = db
        .get_command_log(&log1.id)
        .expect("get_command_log")
        .expect("log1 still preserved");
    assert_eq!(after_thread_del.thread_id, None);
    assert_eq!(after_thread_del.command, "git status");

    // 6. Query filters work as expected.
    let pty_only = db
        .query_command_logs(&CommandLogFilter {
            channel: Some(CommandChannel::InteractivePtyBridge),
            search_text: Some("winget".into()),
            ..Default::default()
        })
        .expect("query_command_logs");
    assert_eq!(pty_only.len(), 1);
    assert_eq!(pty_only[0].command, "winget list");
}

#[test]
fn test_content_addressed_attachments_dedup_and_blob_gc() {
    let (_dir, db) = open_test_db();
    let profile = db.ensure_default_profile().expect("default profile");
    let thread1 = db.create_thread(&profile.id, "T1", None).expect("t1");
    let thread2 = db.create_thread(&profile.id, "T2", None).expect("t2");

    let msg1 = db
        .append_message(
            NewMessage {
                thread_id: thread1.id.clone(),
                role: MessageRole::User,
                content: "screenshot 1".into(),
                thinking: None,
                tool_calls_json: None,
                tool_name: None,
                tool_call_id: None,
                token_estimate: 5,
            },
            &[],
        )
        .expect("msg1");
    let msg2 = db
        .append_message(
            NewMessage {
                thread_id: thread2.id.clone(),
                role: MessageRole::User,
                content: "screenshot 2".into(),
                thinking: None,
                tool_calls_json: None,
                tool_name: None,
                tool_call_id: None,
                token_estimate: 5,
            },
            &[],
        )
        .expect("msg2");

    let shared_bytes = b"fake-jpeg-bytes-shared-across-threads";
    let unique_bytes = b"fake-png-bytes-only-in-thread1";

    let att1 = db
        .save_attachment(
            NewAttachment {
                message_id: Some(msg1.id.clone()),
                mime_type: "image/jpeg".into(),
                original_name: "a.jpg".into(),
                width: 800,
                height: 600,
                ext: "jpg".into(),
            },
            shared_bytes,
        )
        .expect("save att1");

    let att2 = db
        .save_attachment(
            NewAttachment {
                message_id: Some(msg2.id.clone()),
                mime_type: "image/jpeg".into(),
                original_name: "b.jpg".into(),
                width: 800,
                height: 600,
                ext: "jpg".into(),
            },
            shared_bytes,
        )
        .expect("save att2");

    let att_unique = db
        .save_attachment(
            NewAttachment {
                message_id: Some(msg1.id.clone()),
                mime_type: "image/png".into(),
                original_name: "c.png".into(),
                width: 640,
                height: 480,
                ext: "png".into(),
            },
            unique_bytes,
        )
        .expect("save att_unique");

    // Deduplication: identical content shares the exact same sha256 and rel_path `<sha[0..2]>/<sha>.<ext>`.
    assert_eq!(att1.sha256, att2.sha256);
    assert_eq!(att1.rel_path, att2.rel_path);
    assert!(att1.rel_path.starts_with(&att1.sha256[0..2]));
    let shared_abs = db.attachment_abs_path(&att1.rel_path);
    let unique_abs = db.attachment_abs_path(&att_unique.rel_path);
    assert!(shared_abs.is_file());
    assert!(unique_abs.is_file());

    // Delete thread1 -> att1 and att_unique rows cascade-delete, but shared_bytes is still
    // referenced by att2 in thread2!
    assert!(db.delete_thread(&thread1.id).expect("delete thread1"));
    let gc1 = db.gc_unreferenced_blobs().expect("gc after thread1 delete");
    assert_eq!(gc1, 1);
    assert!(!unique_abs.exists(), "unreferenced unique blob must be deleted");
    assert!(shared_abs.exists(), "still-referenced shared blob must survive GC");

    // Delete thread2 -> now shared_bytes has 0 references and must be GC'd.
    assert!(db.delete_thread(&thread2.id).expect("delete thread2"));
    let gc2 = db.gc_unreferenced_blobs().expect("gc after thread2 delete");
    assert_eq!(gc2, 1);
    assert!(!shared_abs.exists(), "unreferenced shared blob must be deleted");
}

#[test]
fn test_scoped_knowledge_always_on_tokens_and_fts5_sanitization() {
    let (_dir, db) = open_test_db();
    let prof_a = db
        .create_profile(NewProfile {
            name: "Profile A".into(),
            base_url: "http://127.0.0.1:11434".into(),
            auth_bearer_token: None,
            custom_headers_json: "{}".into(),
            default_model: String::new(),
            safety_mode: SafetyMode::Review,
            system_prompt: String::new(),
            ollama_options_json: "{}".into(),
            device_slices_json: "{}".into(),
        })
        .expect("prof_a");
    let prof_b = db
        .create_profile(NewProfile {
            name: "Profile B".into(),
            base_url: "http://127.0.0.1:11434".into(),
            auth_bearer_token: None,
            custom_headers_json: "{}".into(),
            default_model: String::new(),
            safety_mode: SafetyMode::Review,
            system_prompt: String::new(),
            ollama_options_json: "{}".into(),
            device_slices_json: "{}".into(),
        })
        .expect("prof_b");

    // Global always_on
    let g_entry = db
        .create_knowledge_entry(NewKnowledgeEntry {
            title: "CLI Help Preference".into(),
            slug: "cli-help-pref".into(),
            scope: KnowledgeScope::Global,
            profile_id: None,
            mode: KnowledgeMode::AlwaysOn,
            tags: "cli help".into(),
            content: "Prefer bounded --help flags before guessing options.".into(),
            enabled: true,
        })
        .expect("g_entry");

    // Profile A always_on
    let pa_entry = db
        .create_knowledge_entry(NewKnowledgeEntry {
            title: "Profile A Note".into(),
            slug: "prof-a-note".into(),
            scope: KnowledgeScope::Profile,
            profile_id: Some(prof_a.id.clone()),
            mode: KnowledgeMode::AlwaysOn,
            tags: "profile".into(),
            content: "Use staging cluster.".into(),
            enabled: true,
        })
        .expect("pa_entry");

    // Profile B always_on (MUST NOT leak to Profile A)
    db.create_knowledge_entry(NewKnowledgeEntry {
        title: "Profile B Secret Rule".into(),
        slug: "prof-b-note".into(),
        scope: KnowledgeScope::Profile,
        profile_id: Some(prof_b.id.clone()),
        mode: KnowledgeMode::AlwaysOn,
        tags: "cli staging".into(),
        content: "Use production cluster.".into(),
        enabled: true,
    })
    .expect("pb_entry");

    // OS:Windows on_demand (`ps-utf8`)
    let win_entry = db
        .create_knowledge_entry(NewKnowledgeEntry {
            title: "PowerShell UTF-8 Output".into(),
            slug: "ps-utf8".into(),
            scope: KnowledgeScope::OsWindows,
            profile_id: None,
            mode: KnowledgeMode::OnDemand,
            tags: "powershell encoding foo:bar".into(),
            content: "Set [Console]::OutputEncoding = [System.Text.Encoding]::UTF8".into(),
            enabled: true,
        })
        .expect("win_entry");

    // OS:Linux on_demand (MUST NOT leak when current_os is Windows)
    db.create_knowledge_entry(NewKnowledgeEntry {
        title: "Linux Journalctl".into(),
        slug: "linux-journal".into(),
        scope: KnowledgeScope::OsLinux,
        profile_id: None,
        mode: KnowledgeMode::OnDemand,
        tags: "systemd logs foo:bar".into(),
        content: "Run journalctl -n 50 --no-pager for foo:bar diagnostics.".into(),
        enabled: true,
    })
    .expect("linux_entry");

    // Disabled global entry (MUST NOT appear in always_on or search)
    db.create_knowledge_entry(NewKnowledgeEntry {
        title: "Disabled Legacy Rule".into(),
        slug: "disabled-legacy".into(),
        scope: KnowledgeScope::Global,
        profile_id: None,
        mode: KnowledgeMode::AlwaysOn,
        tags: "powershell cli".into(),
        content: "Legacy advice".into(),
        enabled: false,
    })
    .expect("disabled_entry");

    // Profile-scoped entry without profile_id must be rejected.
    assert!(db
        .create_knowledge_entry(NewKnowledgeEntry {
            title: "Invalid".into(),
            slug: "invalid-prof".into(),
            scope: KnowledgeScope::Profile,
            profile_id: None,
            mode: KnowledgeMode::OnDemand,
            tags: String::new(),
            content: "bad".into(),
            enabled: true,
        })
        .is_err());

    // Always-on context for Profile A on Windows: only Global + Profile A.
    let bundle = db
        .list_always_on_for_context(&prof_a.id, KnowledgeScope::OsWindows)
        .expect("list_always_on_for_context");
    let slugs: Vec<&str> = bundle.entries.iter().map(|e| e.slug.as_str()).collect();
    assert_eq!(slugs, vec!["cli-help-pref", "prof-a-note"]);
    assert_eq!(
        bundle.total_tokens,
        estimate_tokens(&g_entry.content) + estimate_tokens(&pa_entry.content)
    );

    // FTS5 hostile queries MUST NOT crash and MUST enforce scope + enabled!
    let res_hyphen = db
        .search_knowledge("ps-utf8", &prof_a.id, KnowledgeScope::OsWindows, 5)
        .expect("search ps-utf8");
    assert_eq!(res_hyphen.len(), 1);
    assert_eq!(res_hyphen[0].id, win_entry.id);

    // Same query under OS:Linux should NOT return the OS:Windows entry.
    let res_wrong_os = db
        .search_knowledge("ps-utf8", &prof_a.id, KnowledgeScope::OsLinux, 5)
        .expect("search ps-utf8 on linux");
    assert!(res_wrong_os.is_empty());

    // `--help` matches Global entry safely.
    let res_flag = db
        .search_knowledge("--help", &prof_a.id, KnowledgeScope::OsWindows, 5)
        .expect("search --help");
    assert_eq!(res_flag.len(), 1);
    assert_eq!(res_flag[0].slug, "cli-help-pref");

    // `foo:bar` (colon would normally be an FTS5 column filter error!) returns only Windows entry under Windows.
    let res_colon = db
        .search_knowledge("foo:bar", &prof_a.id, KnowledgeScope::OsWindows, 5)
        .expect("search foo:bar");
    assert_eq!(res_colon.len(), 1);
    assert_eq!(res_colon[0].slug, "ps-utf8");

    // Quotes, operators, and wildcards do not crash FTS5.
    let res_quotes = db
        .search_knowledge(
            r#""staging" AND NOT OR * ^ ()"#,
            &prof_a.id,
            KnowledgeScope::OsWindows,
            5,
        )
        .expect("search quotes/operators");
    assert_eq!(res_quotes.len(), 1);
    assert_eq!(res_quotes[0].slug, "prof-a-note");

    // Pure punctuation returns empty cleanly.
    let res_punct = db
        .search_knowledge("--- :: \"\" ()", &prof_a.id, KnowledgeScope::OsWindows, 5)
        .expect("search punctuation only");
    assert!(res_punct.is_empty());

    // Updating content syncs FTS5 index via `knowledge_au` trigger.
    db.update_knowledge_entry(UpdateKnowledgeEntry {
        id: win_entry.id.clone(),
        title: win_entry.title.clone(),
        slug: win_entry.slug.clone(),
        scope: win_entry.scope,
        profile_id: win_entry.profile_id.clone(),
        mode: win_entry.mode,
        tags: "powershell winget".into(),
        content: "Updated content about wingetutf8".into(),
        enabled: true,
    })
    .expect("update knowledge");

    let res_updated = db
        .search_knowledge("wingetutf8", &prof_a.id, KnowledgeScope::OsWindows, 5)
        .expect("search updated");
    assert_eq!(res_updated.len(), 1);
    assert_eq!(res_updated[0].id, win_entry.id);
}

#[test]
fn test_secret_scrubbing_before_sqlite_persistence() {
    let (_dir, db) = open_test_db();
    let profile = db
        .create_profile(NewProfile {
            name: "Scrub Profile".into(),
            base_url: "https://scrub.trycloudflare.com".into(),
            auth_bearer_token: Some("dynamic_bearer_secret_42".into()),
            custom_headers_json: r#"{"X-CF-Secret":"cf_header_secret_99"}"#.into(),
            default_model: "qwen3.5:9b".into(),
            safety_mode: SafetyMode::Review,
            system_prompt: String::new(),
            ollama_options_json: "{}".into(),
            device_slices_json: "{}".into(),
        })
        .expect("profile");
    let dyn_owned = profile.dynamic_secrets();
    let dyn_refs: Vec<&str> = dyn_owned.iter().map(String::as_str).collect();

    let thread = db
        .create_thread(&profile.id, "Secret Thread", None)
        .expect("thread");

    let pem_block = "-----BEGIN EC PRIVATE KEY-----\nMHcCAQEEIABCDEF\n-----END EC PRIVATE KEY-----";
    let msg = db
        .append_message(
            NewMessage {
                thread_id: thread.id.clone(),
                role: MessageRole::Assistant,
                content: format!(
                    "Auth: Bearer dynamic_bearer_secret_42 https://bob:hunter2@host.io/x {pem_block}"
                ),
                thinking: Some(
                    "Checking header cf_header_secret_99 and key ghp_1234567890abcdef1234567890abcdef1234"
                        .into(),
                ),
                tool_calls_json: Some(
                    r#"[{"function":{"name":"run_command","arguments":{"command":"curl -H 'Authorization: Bearer sk-test1234567890abcdefghij1234' https://x","api_key":"secret_val_abc"}}}]"#
                        .into(),
                ),
                tool_name: None,
                tool_call_id: None,
                token_estimate: 50,
            },
            &dyn_refs,
        )
        .expect("append_message");

    let log = db
        .append_command_log(
            NewCommandLog {
                thread_id: Some(thread.id.clone()),
                message_id: Some(msg.id.clone()),
                channel: CommandChannel::AiRunner,
                safety_mode: SafetyMode::Review,
                decision: CommandDecision::UserApproved,
                command: "curl -H 'X-CF-Secret: cf_header_secret_99' https://user:topsecret@api.test/v1".into(),
                cwd: "C:\\work".into(),
                exit_code: Some(0),
                timed_out: false,
                duration_ms: 25,
                stdout_excerpt: "AWS=AKIAIOSFODNN7EXAMPLE JWT=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0In0.sig1234567890abcdef".into(),
                stderr_excerpt: "PASSWORD=my_db_pass_777 hf_abcdefghijklmnopqrstuvwxyz12".into(),
            },
            &dyn_refs,
        )
        .expect("append_command_log");

    // Verify raw SQLite columns directly to guarantee secrets never reached disk.
    db.with_conn(|conn| {
        let (db_content, db_thinking, db_tool_calls): (String, Option<String>, Option<String>) =
            conn.query_row(
                "SELECT content, thinking, tool_calls_json FROM messages WHERE id = ?1",
                [&msg.id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )?;

        assert!(!db_content.contains("dynamic_bearer_secret_42"));
        assert!(!db_content.contains("hunter2"));
        assert!(!db_content.contains("MHcCAQEEIABCDEF"));
        assert!(db_content.contains(REDACTED_SECRET_MARKER));
        assert!(db_content.contains(REDACTED_PRIVATE_KEY_MARKER));

        let thinking = db_thinking.expect("thinking stored");
        assert!(!thinking.contains("cf_header_secret_99"));
        assert!(!thinking.contains("ghp_123456"));
        assert!(thinking.contains(REDACTED_MARKER));

        let tc = db_tool_calls.expect("tool_calls stored");
        assert!(!tc.contains("sk-test123456"));
        assert!(!tc.contains("secret_val_abc"));

        let (db_cmd, db_stdout, db_stderr): (String, String, String) = conn.query_row(
            "SELECT command, stdout_excerpt, stderr_excerpt FROM command_logs WHERE id = ?1",
            [&log.id],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )?;

        assert!(!db_cmd.contains("cf_header_secret_99"));
        assert!(!db_cmd.contains("topsecret"));
        assert!(!db_stdout.contains("AKIAIOSFODNN7EXAMPLE"));
        assert!(!db_stdout.contains("eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"));
        assert!(!db_stderr.contains("my_db_pass_777"));
        assert!(!db_stderr.contains("hf_abcdefghijklmnopqrstuvwxyz12"));

        Ok(())
    })
    .expect("verify raw SQLite rows");

    // Direct sanity check on public `scrub` / `scrub_with_secrets`.
    assert_eq!(
        scrub("Bearer xoxb-1234567890-abcdef123456"),
        "Bearer [REDACTED]"
    );
    assert_eq!(
        scrub_with_secrets("token=custom_xyz", &["custom_xyz"]),
        "token=[REDACTED_SECRET]"
    );
}
