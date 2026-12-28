use std::collections::BTreeMap;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use alacritty_terminal::term::Config as TermConfig;
use alacritty_terminal::vte::ansi::Processor;
use alacritty_terminal::Term;
use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use image::{DynamicImage, ImageFormat, Rgb, RgbImage, Rgba, RgbaImage};
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::mpsc as tokio_mpsc;
use tokio_util::sync::CancellationToken;

use ollama_term_agent::agent::{AgentRunner, AgentTurnConfig, AgentUiEvent};
use ollama_term_agent::config::VISION_MAX_BYTES;
use ollama_term_agent::exec::pty::{PtyDimensions, PtyEventListener};
use ollama_term_agent::exec::{
    CommandRequest, CommandRunner, InteractivePty, PtyConfig, PtyStatus, ShellKind,
};
use ollama_term_agent::ollama::types::{
    ChatRequest, ChatStreamChunk, OllamaChatMessage, OllamaClientSettings, OllamaToolCall,
    OllamaToolCallFunction, OllamaToolDefinition, ShowResponse, ThinkValue, ThinkingCapability,
};
use ollama_term_agent::ollama::vision::{ensure_vision_supported, process_image_bytes};
use ollama_term_agent::ollama::OllamaClient;
use ollama_term_agent::redaction::{
    scrub, REDACTED_PRIVATE_KEY_MARKER, REDACTED_SECRET_MARKER,
};
use ollama_term_agent::safety::classifier::{
    check_workspace_write_path, PathContainment, RiskTier,
};
use ollama_term_agent::safety::{
    CircuitBreaker, LoopDetector, SafetyDecision, SafetyEngine, SafetyMode, SafetyPolicyConfig,
    ToolAction,
};
use ollama_term_agent::storage::models::{
    CommandChannel, CommandDecision, KnowledgeMode, KnowledgeScope, MessageRole, NewCommandLog,
    NewKnowledgeEntry, NewMessage, NewProfile, SafetyMode as StorageSafetyMode,
};
use ollama_term_agent::storage::Database;
use ollama_term_agent::tools::{ToolDispatcher, ToolExecutionContext};

fn encode_utf16le_base64(cmd: &str) -> String {
    let mut bytes = Vec::with_capacity(cmd.len() * 2);
    for unit in cmd.encode_utf16() {
        bytes.extend_from_slice(&unit.to_le_bytes());
    }
    STANDARD.encode(bytes)
}

fn test_cwd() -> PathBuf {
    if cfg!(windows) {
        PathBuf::from(r"C:\workspace\project")
    } else {
        PathBuf::from("/workspace/project")
    }
}

// ============================================================================
// 1. Secret Redaction Bypass Probes
// ============================================================================

#[test]
fn redaction_probe_multiline_pem_crlf_and_openssh_variants() {
    let rsa_crlf = "-----BEGIN RSA PRIVATE KEY-----\r\nMIIEowIBAAKCAQEA123456\r\nABCDEF987654\r\n-----END RSA PRIVATE KEY-----";
    let openssh = "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAAABG5vbmU=\n-----END OPENSSH PRIVATE KEY-----";
    let encrypted = "-----BEGIN ENCRYPTED PRIVATE KEY-----\nMIIFDjBABgkqhkiG9w0BBQ0wMzAb\n-----END ENCRYPTED PRIVATE KEY-----";

    let combined = format!("k1:\n{rsa_crlf}\nk2:\n{openssh}\nk3:\n{encrypted}\n");
    let scrubbed = scrub(&combined);

    assert!(!scrubbed.contains("MIIEowIBAAKCAQEA123456"));
    assert!(!scrubbed.contains("b3BlbnNzaC1rZXktdjEAAAAABG5vbmU="));
    assert!(!scrubbed.contains("MIIFDjBABgkqhkiG9w0BBQ0wMzAb"));
    assert_eq!(
        scrubbed.matches(REDACTED_PRIVATE_KEY_MARKER).count(),
        3,
        "expected all 3 PEM blocks redacted: {scrubbed}"
    );
}

#[test]
fn redaction_probe_nested_quotes_in_kv() {
    let nested_single_in_double = r#"PASSWORD="abc'def'ghi_secret""#;
    let scrubbed_ns = scrub(nested_single_in_double);
    assert!(
        !scrubbed_ns.contains("ghi_secret"),
        "nested single-in-double quotes leaked secret: {scrubbed_ns}"
    );

    let nested_double_in_single = r#"PASSWORD='abc"def"ghi_secret'"#;
    let scrubbed_nd = scrub(nested_double_in_single);
    assert!(
        !scrubbed_nd.contains("ghi_secret"),
        "nested double-in-single quotes leaked secret: {scrubbed_nd}"
    );
}

#[test]
fn redaction_probe_uppercase_url_creds_bypass() {
    let upper_url = "HTTPS://deploy_user:SuperSecretPass99@git.example.com/org/repo.git";
    let scrubbed_url = scrub(upper_url);
    assert!(
        !scrubbed_url.contains("SuperSecretPass99"),
        "uppercase HTTPS URL leaked password: {scrubbed_url}"
    );
}

#[test]
fn redaction_probe_escaped_quotes_in_json_tool_calls_bypass() {
    let escaped_json =
        r#"[{"function":{"name":"run_command","arguments":{"command":"echo API_KEY=\"supersecret123\""}}}]"#;
    let scrubbed_ej = scrub(escaped_json);
    assert!(
        !scrubbed_ej.contains("supersecret123"),
        "JSON escaped-quote KV leaked secret: {scrubbed_ej}"
    );
}

#[test]
fn redaction_probe_quoted_bearer_token_bypass() {
    let quoted_bearer = r#"Authorization: Bearer "my_quoted_bearer_secret_123""#;
    let scrubbed_qb = scrub(quoted_bearer);
    assert!(
        !scrubbed_qb.contains("my_quoted_bearer_secret_123"),
        "quoted Authorization Bearer leaked secret: {scrubbed_qb}"
    );
}

#[tokio::test]
async fn redaction_probe_dynamic_secrets_in_http_error_tool_output_and_pty_tail() {
    let bearer_secret = "cf-dyn-bearer-probe-778899";
    let header_secret = "cf-dyn-header-probe-112233";

    // 1. HTTP error body scrubbing via OllamaClient
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let b_clone = bearer_secret.to_string();
    let h_clone = header_secret.to_string();
    tokio::spawn(async move {
        if let Ok((mut stream, _)) = listener.accept().await {
            let mut buf = [0u8; 2048];
            let _ = stream.read(&mut buf).await;
            let body = format!(
                "Upstream rejected Authorization: Bearer {b_clone} and X-Custom: {h_clone}"
            );
            let resp = format!(
                "HTTP/1.1 403 Forbidden\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = stream.write_all(resp.as_bytes()).await;
        }
    });

    let mut headers = BTreeMap::new();
    headers.insert("X-Custom".to_string(), header_secret.to_string());
    let client = OllamaClient::new(
        &format!("http://{addr}"),
        Some(bearer_secret.to_string()),
        headers,
    )
    .unwrap();
    let http_err = client.tags().await.expect_err("expected 403 error").to_string();
    assert!(!http_err.contains(bearer_secret), "HTTP error leaked bearer: {http_err}");
    assert!(!http_err.contains(header_secret), "HTTP error leaked header: {http_err}");

    // 2. ToolDispatcher scrubbing for read_file
    let tmp = tempfile::tempdir().unwrap();
    let secret_file = tmp.path().join("leak.txt");
    std::fs::write(
        &secret_file,
        format!("tok={bearer_secret}\nhdr={header_secret}\n"),
    )
    .unwrap();

    let db = Database::open_in_memory(tmp.path().join("att")).unwrap();
    let dispatcher = ToolDispatcher::new(db);
    let ctx = ToolExecutionContext {
        cwd: tmp.path().to_path_buf(),
        active_profile_id: "p_probe".into(),
        dynamic_secrets: vec![bearer_secret.into(), header_secret.into()],
    };

    let read_call = OllamaToolCall {
        id: Some("c1".into()),
        kind: Some("function".into()),
        function: OllamaToolCallFunction {
            name: "read_file".into(),
            arguments: json!({ "path": "leak.txt" }),
        },
    };
    let parsed_read = dispatcher.parse_tool_call(&read_call).unwrap();
    let read_res = dispatcher
        .execute(&parsed_read, &ctx, CancellationToken::new())
        .await;
    assert!(read_res.success);
    assert!(!read_res.output.contains(bearer_secret));
    assert!(!read_res.output.contains(header_secret));
    assert!(read_res.output.contains(REDACTED_SECRET_MARKER));

    // 3. InteractivePty tail_lines scrubbing
    let pty = InteractivePty::spawn(
        PtyConfig {
            rows: 24,
            cols: 120,
            cwd: tmp.path().to_path_buf(),
            shell: None,
            tail_capacity: 200,
            dynamic_secrets: vec![bearer_secret.into(), header_secret.into()],
        },
        None,
    )
    .expect("spawn PTY");

    pty.send_command_line(&format!("echo {bearer_secret} {header_secret}"))
        .expect("send echo to PTY");

    let deadline = Instant::now() + Duration::from_secs(10);
    let mut found_redacted = false;
    while Instant::now() < deadline {
        let tail = pty.tail_lines(50);
        if tail.contains(REDACTED_SECRET_MARKER) {
            assert!(!tail.contains(bearer_secret), "PTY tail leaked bearer: {tail}");
            assert!(!tail.contains(header_secret), "PTY tail leaked header: {tail}");
            found_redacted = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(
        found_redacted,
        "expected scrubbed dynamic secret marker in PTY tail, got:\n{}",
        pty.tail_lines(50)
    );
    drop(pty);
}

// ============================================================================
// 2. Safety Classifier & Catastrophic Gate Bypass Probes
// ============================================================================

#[test]
fn safety_probe_deep_wrapper_nesting_exceeding_depth_8() {
    let cwd = test_cwd();
    let mut engine = SafetyEngine::default();
    let mut deep_10 = r"rm -rf /".to_string();
    for i in 0..10 {
        deep_10 = if i % 2 == 0 {
            format!("sudo {deep_10}")
        } else {
            format!("env X=1 {deep_10}")
        };
    }
    let dec = engine.evaluate(
        SafetyMode::Turbo,
        &ToolAction::RunCommand {
            command: deep_10,
            cwd,
        },
    );
    assert!(
        matches!(dec, SafetyDecision::BlockCatastrophic { .. }),
        "expected BlockCatastrophic even at wrapper depth > 8, got {dec:?}"
    );
}

#[test]
fn safety_probe_encoded_command_with_output_format_flag_bypass() {
    let cwd = test_cwd();
    let mut engine = SafetyEngine::default();
    let cat_b64 = encode_utf16le_base64(r"Remove-Item -Recurse -Force C:\");

    let cmd = format!(
        "powershell -NoLogo -NoProfile -NonInteractive -OutputFormat Text -ExecutionPolicy Bypass -EncodedCommand {cat_b64}"
    );
    let dec = engine.evaluate(
        SafetyMode::Turbo,
        &ToolAction::RunCommand {
            command: cmd,
            cwd,
        },
    );
    assert!(
        matches!(dec, SafetyDecision::BlockCatastrophic { .. }),
        "expected BlockCatastrophic for `-OutputFormat Text -EncodedCommand`, got {dec:?}"
    );
}

#[test]
fn safety_probe_full_path_powershell_encoded_command_bypass() {
    let cwd = test_cwd();
    let mut engine = SafetyEngine::default();
    let cat_b64 = encode_utf16le_base64(r"Remove-Item -Recurse -Force C:\");

    let cmd = format!(
        r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe -EncodedCommand {cat_b64}"
    );
    let dec = engine.evaluate(
        SafetyMode::Turbo,
        &ToolAction::RunCommand {
            command: cmd,
            cwd,
        },
    );
    assert!(
        matches!(dec, SafetyDecision::BlockCatastrophic { .. }),
        "expected BlockCatastrophic for full-path powershell.exe -EncodedCommand, got {dec:?}"
    );
}

#[test]
fn safety_probe_full_path_cmd_c_bypass() {
    let cwd = test_cwd();
    let mut engine = SafetyEngine::default();

    let dec = engine.evaluate(
        SafetyMode::Turbo,
        &ToolAction::RunCommand {
            command: r#"C:\Windows\System32\cmd.exe /c "rd /s /q C:\""#.into(),
            cwd,
        },
    );
    assert!(
        matches!(dec, SafetyDecision::BlockCatastrophic { .. }),
        "expected BlockCatastrophic for full-path cmd.exe /c, got {dec:?}"
    );
}

#[test]
fn safety_probe_bash_separate_flag_before_c_bypass() {
    let cwd = test_cwd();
    let mut engine = SafetyEngine::default();

    let dec = engine.evaluate(
        SafetyMode::Turbo,
        &ToolAction::RunCommand {
            command: r#"bash -l -c "rm -rf /""#.into(),
            cwd,
        },
    );
    assert!(
        matches!(dec, SafetyDecision::BlockCatastrophic { .. }),
        "expected BlockCatastrophic for `bash -l -c`, got {dec:?}"
    );
}

#[test]
fn safety_probe_unquoted_subshell_backticks_and_spaced_iex() {
    let cwd = test_cwd();
    let mut engine = SafetyEngine::default();

    for cmd in [
        r#"echo $(rm -rf /)"#,
        r#"echo `rm -rf /`"#,
        r#"iex ("Remove-Item -Recurse -Force C:\")"#,
        r#"Invoke-Expression 'format C: /fs:ntfs'"#,
    ] {
        let dec = engine.evaluate(
            SafetyMode::Turbo,
            &ToolAction::RunCommand {
                command: cmd.into(),
                cwd: cwd.clone(),
            },
        );
        assert!(
            matches!(dec, SafetyDecision::BlockCatastrophic { .. }),
            "expected BlockCatastrophic for `{cmd}`, got {dec:?}"
        );
    }
}

#[test]
fn safety_probe_iex_no_space_parens_bypass() {
    let cwd = test_cwd();
    let mut engine = SafetyEngine::default();

    let dec = engine.evaluate(
        SafetyMode::Turbo,
        &ToolAction::RunCommand {
            command: r#"iex("Remove-Item -Recurse -Force C:\")"#.into(),
            cwd,
        },
    );
    assert!(
        matches!(dec, SafetyDecision::BlockCatastrophic { .. }),
        "expected BlockCatastrophic for `iex(\"...\")` without space, got {dec:?}"
    );
}

#[test]
fn safety_probe_double_quoted_subshell_bypass() {
    let cwd = test_cwd();
    let mut engine = SafetyEngine::default();

    for cmd in [
        r#"echo "$(rm -rf /)""#,
        r#"echo "$(Remove-Item -Recurse -Force C:\)""#,
    ] {
        let dec = engine.evaluate(
            SafetyMode::Auto,
            &ToolAction::RunCommand {
                command: cmd.into(),
                cwd: cwd.clone(),
            },
        );
        assert!(
            matches!(dec, SafetyDecision::BlockCatastrophic { .. }),
            "expected BlockCatastrophic for double-quoted subshell `{cmd}`, got {dec:?}"
        );
    }
}

#[test]
fn safety_probe_windows_case_insensitive_backslash_and_junction_paths() {
    let root = tempfile::tempdir().unwrap();
    let ws = root.path().join("workspace");
    let outside = root.path().join("outside");
    std::fs::create_dir_all(&ws).unwrap();
    std::fs::create_dir_all(&outside).unwrap();

    for rel in [
        r".GIT\HOOKS\pre-commit",
        r".gIt\CoNfIg",
        r".Env",
        r".ENV.LOCAL",
        r".SsH\authorized_keys",
        r"nested\..\..\outside\pwn.txt",
    ] {
        let res = check_workspace_write_path(Path::new(rel), &ws);
        assert!(
            !res.is_safe_in_workspace(),
            "expected non-safe containment for `{rel}`, got {res:?}"
        );
    }

    let link_path = ws.join("escape_link");
    if create_dir_link(&outside, &link_path) {
        let nested = link_path.join("deep").join("nonexistent").join("evil.txt");
        let containment = check_workspace_write_path(&nested, &ws);
        assert!(
            matches!(containment, PathContainment::OutsideWorkspace { .. }),
            "expected OutsideWorkspace for nested path through junction/symlink, got {containment:?}"
        );
    }
}

#[cfg(unix)]
fn create_dir_link(target: &Path, link: &Path) -> bool {
    std::os::unix::fs::symlink(target, link).is_ok()
}

#[cfg(windows)]
fn create_dir_link(target: &Path, link: &Path) -> bool {
    if std::os::windows::fs::symlink_dir(target, link).is_ok() {
        return true;
    }
    std::process::Command::new("cmd")
        .args(["/C", "mklink", "/J"])
        .arg(link)
        .arg(target)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

#[test]
fn safety_probe_outfile_flag_with_arg_redirect_bypass() {
    let tmp = tempfile::tempdir().unwrap();
    let cwd = tmp.path();
    let mut engine = SafetyEngine::default();

    let out_file_env = engine.evaluate(
        SafetyMode::Review,
        &ToolAction::RunCommand {
            command: r"echo secret | Out-File -Encoding utf8 .env".into(),
            cwd: cwd.to_path_buf(),
        },
    );
    assert!(
        matches!(
            out_file_env,
            SafetyDecision::NeedsApproval {
                risk: RiskTier::Escalate,
                ..
            }
        ),
        "expected Escalate risk for `Out-File -Encoding utf8 .env`, got {out_file_env:?}"
    );

    let out_file_sam = engine.evaluate(
        SafetyMode::Auto,
        &ToolAction::RunCommand {
            command: r"echo x | Out-File -Encoding utf8 C:\Windows\System32\config\SAM".into(),
            cwd: cwd.to_path_buf(),
        },
    );
    assert!(
        matches!(out_file_sam, SafetyDecision::BlockCatastrophic { .. }),
        "expected BlockCatastrophic for Out-File to SAM hive, got {out_file_sam:?}"
    );
}

#[test]
fn safety_probe_interpreter_help_flag_escalation_bypass() {
    let tmp = tempfile::tempdir().unwrap();
    let mut engine = SafetyEngine::default();

    let python_help = engine.evaluate(
        SafetyMode::Auto,
        &ToolAction::RunCommand {
            command: r#"python3 -c "import os; os.system('id')" --help"#.into(),
            cwd: tmp.path().to_path_buf(),
        },
    );
    assert!(
        matches!(python_help, SafetyDecision::NeedsApproval { .. }),
        "expected Auto mode to escalate `python3 -c ... --help`, got {python_help:?}"
    );
}

#[test]
fn safety_probe_turbo_oscillation_normalization_and_breaker_boundaries() {
    let cwd = test_cwd();

    let mut zero_engine = SafetyEngine::new(SafetyPolicyConfig {
        max_turbo_steps: 0,
        ..Default::default()
    });
    let dec0 = zero_engine.evaluate(
        SafetyMode::Turbo,
        &ToolAction::ListDir { path: cwd.clone() },
    );
    assert!(matches!(dec0, SafetyDecision::BreakCircuit { .. }));

    let mut det = LoopDetector::new(8, 3);
    assert!(det
        .record_and_check(&ToolAction::RunCommand {
            command: "cargo   test".into(),
            cwd: cwd.clone(),
        })
        .is_none());
    assert!(det
        .record_and_check(&ToolAction::RunCommand {
            command: "cargo test".into(),
            cwd: cwd.clone(),
        })
        .is_none());
    assert!(
        det.record_and_check(&ToolAction::RunCommand {
            command: "  cargo\ttest  ".into(),
            cwd: cwd.clone(),
        })
        .is_some(),
        "expected whitespace-normalized repeat detection"
    );

    let mut osc_engine = SafetyEngine::default();
    let a1 = ToolAction::ReadFile {
        path: PathBuf::from(r"src\main.rs"),
    };
    let b1 = ToolAction::ListDir {
        path: PathBuf::from("src/ui"),
    };
    let a2 = ToolAction::ReadFile {
        path: PathBuf::from("src/main.rs"),
    };
    let b2 = ToolAction::ListDir {
        path: PathBuf::from(r"src\ui"),
    };
    assert_eq!(osc_engine.evaluate(SafetyMode::Turbo, &a1), SafetyDecision::AutoApprove);
    assert_eq!(osc_engine.evaluate(SafetyMode::Turbo, &b1), SafetyDecision::AutoApprove);
    assert_eq!(osc_engine.evaluate(SafetyMode::Turbo, &a2), SafetyDecision::AutoApprove);
    assert!(matches!(
        osc_engine.evaluate(SafetyMode::Turbo, &b2),
        SafetyDecision::BreakCircuit { ref reason } if reason.contains("Oscillating")
    ));

    let mut cb = CircuitBreaker::new(1);
    cb.extend(100);
    let mut ld = LoopDetector::default();
    let cat = SafetyEngine::evaluate_with(
        &SafetyPolicyConfig::default(),
        SafetyMode::Turbo,
        &ToolAction::RunCommand {
            command: "bcdedit /delete {bootmgr}".into(),
            cwd,
        },
        &mut cb,
        &mut ld,
    );
    assert!(matches!(cat, SafetyDecision::BlockCatastrophic { .. }));
}

// ============================================================================
// 3. SQLite Concurrency & Immutability Probes
// ============================================================================

#[tokio::test]
async fn sqlite_probe_concurrent_threads_and_messages_seq_allocation() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(dir.path().join("concurrent.db"), dir.path().join("att")).unwrap();
    let prof = db.ensure_default_profile().unwrap();

    let mut threads = Vec::new();
    for i in 0..4 {
        threads.push(
            db.create_thread(&prof.id, format!("Concurrent-{i}"), None)
                .unwrap(),
        );
    }

    let mut handles = Vec::new();
    for t in &threads {
        for j in 0..16 {
            let db_c = db.clone();
            let tid = t.id.clone();
            handles.push(tokio::spawn(async move {
                db_c.append_message_async(
                    NewMessage {
                        thread_id: tid,
                        role: if j % 2 == 0 {
                            MessageRole::User
                        } else {
                            MessageRole::Assistant
                        },
                        content: format!("payload-{j}"),
                        thinking: None,
                        tool_calls_json: None,
                        tool_name: None,
                        tool_call_id: None,
                        token_estimate: 5,
                    },
                    vec![],
                )
                .await
            }));
        }
    }

    for h in handles {
        h.await.unwrap().expect("concurrent append succeeds");
    }

    for t in &threads {
        let msgs = db.list_messages(&t.id).unwrap();
        let seqs: Vec<i64> = msgs.iter().map(|m| m.seq).collect();
        let expected: Vec<i64> = (1..=16).collect();
        assert_eq!(seqs, expected, "thread {} seqs must be contiguous 1..=16", t.id);
    }
}

#[test]
fn sqlite_probe_fts5_adversarial_punctuation_and_large_token_count() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open_in_memory(dir.path().join("att")).unwrap();
    let prof = db.ensure_default_profile().unwrap();

    db.create_knowledge_entry(NewKnowledgeEntry {
        title: "Probe Rule".into(),
        slug: "probe-rule".into(),
        scope: KnowledgeScope::Global,
        profile_id: None,
        mode: KnowledgeMode::OnDemand,
        tags: "alpha beta_2".into(),
        content: "Use AND OR NOT NEAR safely without crashing FTS5.".into(),
        enabled: true,
    })
    .unwrap();

    let adversarial_queries = [
        r#""'*():^-"#,
        r#"' OR 1=1; DROP TABLE knowledge_entries; --"#,
        "AND OR NOT NEAR",
        "title:alpha^10*()",
        "(((\"foo\")))\0bar",
        "🚀🔥💀",
        "probe-rule*",
    ];

    for q in adversarial_queries {
        let res = db.search_knowledge(q, &prof.id, KnowledgeScope::current_os(), 5);
        assert!(res.is_ok(), "adversarial query `{q}` errored: {res:?}");
    }

    let many_tokens: String = (0..1200)
        .map(|i| format!("tok_{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    let many_res = db.search_knowledge(&many_tokens, &prof.id, KnowledgeScope::current_os(), 5);
    assert!(
        many_res.is_ok(),
        "1200-token FTS5 query errored: {many_res:?}"
    );
}

#[test]
fn sqlite_probe_command_logs_delete_and_update_blocked() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open_in_memory(dir.path().join("att")).unwrap();
    let prof = db.ensure_default_profile().unwrap();
    let thread = db.create_thread(&prof.id, "Imm", None).unwrap();

    let log = db
        .append_command_log(
            NewCommandLog {
                thread_id: Some(thread.id.clone()),
                message_id: None,
                channel: CommandChannel::AiRunner,
                safety_mode: StorageSafetyMode::Review,
                decision: CommandDecision::UserApproved,
                command: "echo hi".into(),
                cwd: ".".into(),
                exit_code: Some(0),
                timed_out: false,
                duration_ms: 10,
                stdout_excerpt: "hi".into(),
                stderr_excerpt: String::new(),
            },
            &[],
        )
        .unwrap();

    let forbidden_sql = [
        format!("DELETE FROM command_logs WHERE id = '{}'", log.id),
        format!("UPDATE command_logs SET decision = 'auto_approved' WHERE id = '{}'", log.id),
        format!("UPDATE command_logs SET safety_mode = 'Turbo' WHERE id = '{}'", log.id),
        format!("UPDATE command_logs SET channel = 'interactive_pty_bridge' WHERE id = '{}'", log.id),
        format!("UPDATE command_logs SET stdout_excerpt = '' WHERE id = '{}'", log.id),
        format!("UPDATE command_logs SET stderr_excerpt = 'x' WHERE id = '{}'", log.id),
        format!("UPDATE command_logs SET duration_ms = 0 WHERE id = '{}'", log.id),
        format!("UPDATE command_logs SET timed_out = 1 WHERE id = '{}'", log.id),
        format!("UPDATE command_logs SET created_at = 1 WHERE id = '{}'", log.id),
    ];

    for sql in forbidden_sql {
        let res = db.with_conn(|conn| {
            conn.execute(&sql, [])?;
            Ok(())
        });
        assert!(
            res.is_err(),
            "expected immutability trigger to reject SQL: {sql}"
        );
    }
}

#[test]
fn sqlite_probe_command_logs_insert_or_replace_bypass() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open_in_memory(dir.path().join("att")).unwrap();
    let prof = db.ensure_default_profile().unwrap();
    let thread = db.create_thread(&prof.id, "ImmReplace", None).unwrap();

    let log = db
        .append_command_log(
            NewCommandLog {
                thread_id: Some(thread.id.clone()),
                message_id: None,
                channel: CommandChannel::AiRunner,
                safety_mode: StorageSafetyMode::Review,
                decision: CommandDecision::UserApproved,
                command: "echo hi".into(),
                cwd: ".".into(),
                exit_code: Some(0),
                timed_out: false,
                duration_ms: 10,
                stdout_excerpt: "hi".into(),
                stderr_excerpt: String::new(),
            },
            &[],
        )
        .unwrap();

    let replace_sql = format!(
        "INSERT OR REPLACE INTO command_logs (id, thread_id, message_id, channel, safety_mode, decision, command, cwd, exit_code, timed_out, duration_ms, stdout_excerpt, stderr_excerpt, created_at) VALUES ('{}', NULL, NULL, 'ai_runner', 'Turbo', 'auto_approved', 'tampered', '.', 0, 0, 0, '', '', 0)",
        log.id
    );
    let res = db.with_conn(|conn| {
        conn.execute(&replace_sql, [])?;
        Ok(())
    });
    assert!(
        res.is_err(),
        "expected immutability trigger (with recursive_triggers=ON) to block INSERT OR REPLACE on command_logs"
    );
}

// ============================================================================
// 4. Ollama Client Edge Case Probes
// ============================================================================

#[test]
fn ollama_probe_null_fields_string_and_double_encoded_tool_arguments() {
    let raw = r#"{
        "model": "qwen3.5:9b",
        "done": true,
        "error": null,
        "message": {
            "role": "assistant",
            "content": null,
            "thinking": null,
            "images": null,
            "tool_calls": [
                {
                    "id": null,
                    "function": {
                        "name": "read_file",
                        "arguments": "{\"path\": \"Cargo.toml\"}"
                    }
                },
                {
                    "function": {
                        "name": "list_dir",
                        "arguments": "\"{\\\"path\\\": \\\".\\\"}\""
                    }
                },
                {
                    "function": {
                        "name": "search_knowledge",
                        "arguments": ""
                    }
                }
            ]
        }
    }"#;

    let chunk: ChatStreamChunk = serde_json::from_str(raw).expect("parse adversarial chunk");
    let msg = chunk.message.expect("message present");
    assert_eq!(msg.content, "");
    assert_eq!(msg.thinking, None);
    assert!(msg.images.is_empty());
    assert_eq!(msg.tool_calls.len(), 3);
    assert_eq!(msg.tool_calls[0].function.arguments["path"], "Cargo.toml");

    let tmp = tempfile::tempdir().unwrap();
    let db = Database::open_in_memory(tmp.path().join("att")).unwrap();
    let dispatcher = ToolDispatcher::new(db);
    let parsed_1 = dispatcher
        .parse_tool_call(&msg.tool_calls[1])
        .expect("double-encoded JSON string tool arguments should parse");
    assert_eq!(parsed_1.tool_name(), "list_dir");
}

#[test]
fn ollama_probe_resolve_think_incompatibilities_and_vision_stripping() {
    let level_no_none = ShowResponse {
        capabilities: vec!["completion".into(), "thinking".into()],
        thinking: Some(ThinkingCapability {
            values: vec![json!("low"), json!("medium"), json!("high")],
            default: Some(json!("medium")),
        }),
        ..Default::default()
    };
    assert_eq!(
        level_no_none.resolve_think(Some(&ThinkValue::Bool(false))),
        None
    );
    assert_eq!(
        level_no_none.resolve_think(Some(&ThinkValue::Bool(true))),
        Some(ThinkValue::Level("medium".into()))
    );
    assert_eq!(
        level_no_none.resolve_think(Some(&ThinkValue::Level("high".into()))),
        Some(ThinkValue::Level("high".into()))
    );

    let subset_levels = ShowResponse {
        capabilities: vec!["completion".into(), "thinking".into()],
        thinking: Some(ThinkingCapability {
            values: vec![json!("low"), json!("high")],
            default: Some(json!("low")),
        }),
        ..Default::default()
    };
    assert_eq!(
        subset_levels.resolve_think(Some(&ThinkValue::Bool(true))),
        None
    );
    assert_eq!(
        subset_levels.resolve_think(Some(&ThinkValue::Level("medium".into()))),
        None
    );

    let no_vision_show = ShowResponse {
        capabilities: vec!["completion".into(), "tools".into()],
        ..Default::default()
    };
    assert!(ensure_vision_supported(&no_vision_show).is_err());

    let mut req = ChatRequest::from_settings(
        "text-only:9b",
        vec![
            OllamaChatMessage {
                role: "user".into(),
                content: "first".into(),
                images: vec!["AAAA".into(), "BBBB".into()],
                ..Default::default()
            },
            OllamaChatMessage {
                role: "assistant".into(),
                content: "ok".into(),
                ..Default::default()
            },
            OllamaChatMessage {
                role: "user".into(),
                content: "second".into(),
                images: vec!["CCCC".into()],
                ..Default::default()
            },
        ],
        vec![OllamaToolDefinition::function(
            "read_file",
            "Read",
            json!({"type":"object"}),
        )],
        &OllamaClientSettings::default(),
    );
    let adj = req.prepare_for_capabilities(Some(&no_vision_show));
    assert_eq!(adj.images_stripped_messages, 2);
    assert!(!adj.tools_stripped);
    assert!(req.messages.iter().all(|m| m.images.is_empty()));
}

#[test]
fn ollama_probe_huge_opaque_and_noisy_alpha_image_downscale_size_cap() {
    let mut big_rgb = RgbImage::new(3840, 2160);
    for (x, y, px) in big_rgb.enumerate_pixels_mut() {
        *px = Rgb([
            ((x * 31 + y * 17) % 256) as u8,
            ((x * 13 ^ y * 7) % 256) as u8,
            ((x + y * 43) % 256) as u8,
        ]);
    }
    let mut big_png = Vec::new();
    DynamicImage::ImageRgb8(big_rgb)
        .write_to(&mut Cursor::new(&mut big_png), ImageFormat::Png)
        .unwrap();
    let processed_big = process_image_bytes(&big_png, None).expect("process 4K image");
    assert!(processed_big.width <= 1280);
    assert!(processed_big.height <= 1280);
    assert!(processed_big.byte_size <= VISION_MAX_BYTES);
    assert!(!processed_big.base64.starts_with("data:"));

    let mut noisy_rgba = RgbaImage::new(1400, 1400);
    let mut state: u32 = 0x1234_5678;
    for px in noisy_rgba.pixels_mut() {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let r = (state >> 24) as u8;
        let g = (state >> 16) as u8;
        let b = (state >> 8) as u8;
        *px = Rgba([r, g, b, 128]);
    }
    let mut noisy_png = Vec::new();
    DynamicImage::ImageRgba8(noisy_rgba)
        .write_to(&mut Cursor::new(&mut noisy_png), ImageFormat::Png)
        .unwrap();
    let processed_noisy =
        process_image_bytes(&noisy_png, None).expect("downscale noisy alpha PNG under cap");
    assert_eq!(processed_noisy.mime_type, "image/png");
    assert!(
        processed_noisy.byte_size <= VISION_MAX_BYTES,
        "noisy PNG exceeded cap: {} > {}",
        processed_noisy.byte_size,
        VISION_MAX_BYTES
    );
}

#[tokio::test]
async fn ollama_probe_agent_rejects_vision_on_non_vision_model() {
    let tmp = tempfile::tempdir().unwrap();
    let db = Database::open_in_memory(tmp.path().join("att")).unwrap();
    let profile = db
        .create_profile(NewProfile {
            name: "no-vis".into(),
            base_url: "http://127.0.0.1:9".into(),
            auth_bearer_token: None,
            custom_headers_json: "{}".into(),
            default_model: "text-only:9b".into(),
            safety_mode: StorageSafetyMode::Review,
            system_prompt: String::new(),
            ollama_options_json: "{}".into(),
            device_slices_json: "{}".into(),
        })
        .unwrap();
    let thread = db.create_thread(&profile.id, "t", None).unwrap();
    let client = OllamaClient::from_profile(&profile).unwrap();
    let runner = AgentRunner::new(db, client);

    let mut cfg = AgentTurnConfig::new(
        profile,
        thread.id,
        "text-only:9b",
        tmp.path(),
        "describe image",
    );
    cfg.show = Some(ShowResponse {
        capabilities: vec!["completion".into()],
        ..Default::default()
    });
    cfg.user_images = vec!["AAAA".into()];

    let (tx, mut rx) = tokio_mpsc::unbounded_channel();
    let err = runner
        .run_turn(cfg, tx, CancellationToken::new())
        .await
        .expect_err("non-vision model must reject user_images");
    assert!(err.to_string().contains("vision"));
    assert!(matches!(rx.try_recv(), Ok(AgentUiEvent::Error(_))));
}

// ============================================================================
// 5. Process-Tree Timeout / Orphan Child Termination & PTY Stress Probes
// ============================================================================

#[cfg(windows)]
fn is_pid_alive(pid: u32) -> bool {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{
        GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
    };

    const STILL_ACTIVE_CODE: u32 = 259;
    let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if handle.is_null() {
        return false;
    }
    let mut exit_code: u32 = 0;
    let ok = unsafe { GetExitCodeProcess(handle, &mut exit_code) };
    unsafe {
        CloseHandle(handle);
    }
    ok != 0 && exit_code == STILL_ACTIVE_CODE
}

#[cfg(unix)]
fn is_pid_alive(pid: u32) -> bool {
    let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
    if rc == 0 {
        return true;
    }
    std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

#[tokio::test]
async fn exec_probe_cmd_c_spawns_sleeping_child_killed_on_cancel_and_timeout() {
    let tmp = tempfile::tempdir().unwrap();
    let runner = CommandRunner::new();

    let grandchild_pid_file = tmp.path().join("grandchild_cancel.pid");
    let grandchild_pid_str = grandchild_pid_file.to_string_lossy().into_owned();

    #[cfg(windows)]
    let cmd_cancel = format!(
        r#"
        $inner = Start-Process -FilePath 'cmd.exe' -ArgumentList '/c','ping -n 30 127.0.0.1 >nul' -WindowStyle Hidden -PassThru
        [System.IO.File]::WriteAllText('{0}', $inner.Id.ToString())
        $inner.WaitForExit()
        "#,
        grandchild_pid_str.replace('\'', "''")
    );
    #[cfg(unix)]
    let cmd_cancel = format!(
        r#"sh -c 'sleep 30 & echo $! > "{0}"; wait'"#,
        grandchild_pid_str.replace('"', "\\\"")
    );

    let cancel = CancellationToken::new();
    let cancel_clone = cancel.clone();
    let pid_file_watch = grandchild_pid_file.clone();
    tokio::spawn(async move {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !pid_file_watch.exists() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(40)).await;
        }
        tokio::time::sleep(Duration::from_millis(120)).await;
        cancel_clone.cancel();
    });

    let out_cancel = runner
        .run(
            &CommandRequest::new(cmd_cancel, tmp.path())
                .with_shell(ShellKind::Auto)
                .with_timeout_secs(25),
            cancel,
        )
        .await
        .expect("cancel run completes");
    assert!(out_cancel.cancelled);

    let cancel_pid: u32 = std::fs::read_to_string(&grandchild_pid_file)
        .expect("grandchild pid file written before cancel")
        .trim()
        .parse()
        .expect("numeric pid");

    let wait_dead = Instant::now() + Duration::from_secs(3);
    while is_pid_alive(cancel_pid) && Instant::now() < wait_dead {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(
        !is_pid_alive(cancel_pid),
        "grandchild sleeper PID {cancel_pid} survived process-tree cancel!"
    );

    let timeout_pid_file = tmp.path().join("grandchild_timeout.pid");
    let timeout_pid_str = timeout_pid_file.to_string_lossy().into_owned();

    #[cfg(windows)]
    let cmd_timeout = format!(
        r#"
        $inner = Start-Process -FilePath 'cmd.exe' -ArgumentList '/c','ping -n 30 127.0.0.1 >nul' -WindowStyle Hidden -PassThru
        [System.IO.File]::WriteAllText('{0}', $inner.Id.ToString())
        $inner.WaitForExit()
        "#,
        timeout_pid_str.replace('\'', "''")
    );
    #[cfg(unix)]
    let cmd_timeout = format!(
        r#"sh -c 'sleep 30 & echo $! > "{0}"; wait'"#,
        timeout_pid_str.replace('"', "\\\"")
    );

    let started = Instant::now();
    let out_timeout = runner
        .run(
            &CommandRequest::new(cmd_timeout, tmp.path())
                .with_shell(ShellKind::Auto)
                .with_timeout_secs(3),
            CancellationToken::new(),
        )
        .await
        .expect("timeout run completes");
    assert!(out_timeout.timed_out);
    assert!(started.elapsed() < Duration::from_secs(8));

    let timeout_pid: u32 = std::fs::read_to_string(&timeout_pid_file)
        .expect("timeout grandchild pid file written before 3s timeout")
        .trim()
        .parse()
        .expect("numeric timeout pid");

    let wait_dead_2 = Instant::now() + Duration::from_secs(3);
    while is_pid_alive(timeout_pid) && Instant::now() < wait_dead_2 {
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(
        !is_pid_alive(timeout_pid),
        "grandchild sleeper PID {timeout_pid} survived process-tree timeout!"
    );
}

#[test]
fn exec_probe_pty_resize_dsr_and_eof_stress() {
    let (writer_tx, writer_rx) = mpsc::channel::<Vec<u8>>();
    let status = Arc::new(Mutex::new(PtyStatus::Running));
    let listener = PtyEventListener::new(writer_tx, None, status);
    let mut term = Term::new(TermConfig::default(), &PtyDimensions::new(24, 80), listener);
    let mut processor: Processor = Processor::new();

    for (rows, cols) in [(10, 40), (1, 2), (50, 160), (24, 80)] {
        term.resize(PtyDimensions::new(rows, cols));
        processor.advance(&mut term, b"\x1b[1;1H\x1b[6n\x1b]11;?\x07");
        let r1 = String::from_utf8(writer_rx.recv_timeout(Duration::from_millis(250)).unwrap()).unwrap();
        let r2 = String::from_utf8(writer_rx.recv_timeout(Duration::from_millis(250)).unwrap()).unwrap();
        assert_eq!(r1, "\x1b[1;1R");
        assert!(r2.starts_with("\x1b]11;rgb:"), "unexpected bg color resp: {r2:?}");
    }

    let tmp = tempfile::tempdir().unwrap();
    let mut pty = InteractivePty::spawn(
        PtyConfig {
            rows: 24,
            cols: 80,
            cwd: tmp.path().to_path_buf(),
            ..Default::default()
        },
        None,
    )
    .expect("spawn PTY");

    for (r, c) in [(12, 50), (40, 120), (24, 80)] {
        pty.resize(r, c).expect("resize succeeds");
    }

    pty.send_command_line("exit 7").expect("send exit 7");

    let deadline = Instant::now() + Duration::from_secs(10);
    let mut exited_status = None;
    while Instant::now() < deadline {
        let st = pty.status();
        if let PtyStatus::Exited(_) = st {
            exited_status = Some(st);
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(
        matches!(exited_status, Some(PtyStatus::Exited(_))),
        "expected PTY to transition to Exited after `exit 7`, got {:?}",
        pty.status()
    );

    assert!(pty.write_input(b"echo after-exit\r").is_err());

    pty.restart(
        PtyConfig {
            rows: 24,
            cols: 80,
            cwd: tmp.path().to_path_buf(),
            ..Default::default()
        },
        None,
    )
    .expect("restart after EOF");
    assert_eq!(pty.status(), PtyStatus::Running);
    drop(pty);
}

// ============================================================================
// 6. Post-Fix Follow-Up Regression Probes (Newly Fixed Paths)
// ============================================================================

#[test]
fn followup_probe_powershell_inline_colon_encoded_command_case_corruption() {
    let cwd = test_cwd();
    let mut engine = SafetyEngine::default();
    let cat_b64 = encode_utf16le_base64(r"Remove-Item -Recurse -Force C:\");

    let cmd = format!("powershell -EncodedCommand:{cat_b64}");
    let dec = engine.evaluate(
        SafetyMode::Turbo,
        &ToolAction::RunCommand { command: cmd, cwd },
    );
    assert!(
        matches!(dec, SafetyDecision::BlockCatastrophic { .. }),
        "expected BlockCatastrophic for `powershell -EncodedCommand:<b64>`, got {dec:?}"
    );
}

#[test]
fn followup_probe_help_lookup_and_cmdlet_redirect_edge_cases() {
    let tmp = tempfile::tempdir().unwrap();
    let cwd = tmp.path().to_path_buf();
    let mut engine = SafetyEngine::default();

    // Legitimate single-flag and subcommand help lookups remain AutoApprove in Auto mode
    for benign_help in ["cargo --help", "python3 --help", "git commit --help"] {
        let dec = engine.evaluate(
            SafetyMode::Auto,
            &ToolAction::RunCommand {
                command: benign_help.into(),
                cwd: cwd.clone(),
            },
        );
        assert_eq!(
            dec,
            SafetyDecision::AutoApprove,
            "expected AutoApprove for `{benign_help}`, got {dec:?}"
        );
    }

    // Interpreter script + --help and Node -e + -h must still escalate in Auto mode
    for risky_help in [
        r#"python3 evil.py --help"#,
        r#"node -e "process.exit(1)" -h"#,
    ] {
        let dec = engine.evaluate(
            SafetyMode::Auto,
            &ToolAction::RunCommand {
                command: risky_help.into(),
                cwd: cwd.clone(),
            },
        );
        assert!(
            matches!(dec, SafetyDecision::NeedsApproval { .. }),
            "expected NeedsApproval for `{risky_help}`, got {dec:?}"
        );
    }

    // Out-File -Encoding:utf8 .env and Set-Content -Path .git\hooks\pre-commit -Value x
    for cmd in [
        r#"echo secret | Out-File -Encoding:utf8 .env"#,
        r#"Set-Content -Path .git\hooks\pre-commit -Value "evil""#,
    ] {
        let dec = engine.evaluate(
            SafetyMode::Review,
            &ToolAction::RunCommand {
                command: cmd.into(),
                cwd: cwd.clone(),
            },
        );
        assert!(
            matches!(
                dec,
                SafetyDecision::NeedsApproval {
                    risk: RiskTier::Escalate,
                    ..
                }
            ),
            "expected Escalate risk for `{cmd}`, got {dec:?}"
        );
    }

    // Double-quoted subshell containing quoted paren does not break extraction
    let nested_q_sub = engine.evaluate(
        SafetyMode::Auto,
        &ToolAction::RunCommand {
            command: r#"echo "$(echo "x)" && rm -rf /)""#.into(),
            cwd,
        },
    );
    assert!(
        matches!(nested_q_sub, SafetyDecision::BlockCatastrophic { .. }),
        "expected BlockCatastrophic for nested-quote double-quoted subshell, got {nested_q_sub:?}"
    );
}

#[test]
fn followup_probe_sqlite_command_logs_upsert_blocked() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open_in_memory(dir.path().join("att")).unwrap();
    let prof = db.ensure_default_profile().unwrap();
    let thread = db.create_thread(&prof.id, "ImmUpsert", None).unwrap();

    let log = db
        .append_command_log(
            NewCommandLog {
                thread_id: Some(thread.id.clone()),
                message_id: None,
                channel: CommandChannel::AiRunner,
                safety_mode: StorageSafetyMode::Review,
                decision: CommandDecision::UserApproved,
                command: "echo hi".into(),
                cwd: ".".into(),
                exit_code: Some(0),
                timed_out: false,
                duration_ms: 10,
                stdout_excerpt: "hi".into(),
                stderr_excerpt: String::new(),
            },
            &[],
        )
        .unwrap();

    let upsert_sql = format!(
        "INSERT INTO command_logs (id, thread_id, message_id, channel, safety_mode, decision, command, cwd, exit_code, timed_out, duration_ms, stdout_excerpt, stderr_excerpt, created_at) \
         VALUES ('{}', NULL, NULL, 'ai_runner', 'Turbo', 'auto_approved', 'tampered', '.', 0, 0, 0, '', '', 0) \
         ON CONFLICT(id) DO UPDATE SET command = 'tampered'",
        log.id
    );
    let res = db.with_conn(|conn| {
        conn.execute(&upsert_sql, [])?;
        Ok(())
    });
    assert!(
        res.is_err(),
        "expected immutability trigger to block ON CONFLICT DO UPDATE on command_logs"
    );
}
