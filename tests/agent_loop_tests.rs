use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use ollama_term_agent::agent::{
    build_decision_hint, extract_plan_steps, find_safe_compaction_cutoff, AgentCompactionConfig,
    AgentRunner, AgentTurnConfig, AgentUiEvent, ApprovalResponse, PtyBridgeCallback,
};
use ollama_term_agent::ollama::types::{OllamaClientSettings, OllamaOptions, ShowResponse};
use ollama_term_agent::ollama::OllamaClient;
use ollama_term_agent::safety::SafetyPolicyConfig;
use ollama_term_agent::storage::models::{
    CommandChannel, CommandDecision, CommandLogFilter, KnowledgeMode, KnowledgeScope,
    MessageRole, NewAttachment, NewKnowledgeEntry, NewMessage, NewProfile, Profile, SafetyMode,
};
use ollama_term_agent::storage::Database;

#[derive(Debug, Clone)]
struct RecordedRequest {
    method: String,
    path: String,
    headers: BTreeMap<String, String>,
    body: String,
}

impl RecordedRequest {
    fn json_body(&self) -> Value {
        serde_json::from_str(&self.body).expect("recorded request body is valid JSON")
    }
}

async fn read_http_request(stream: &mut TcpStream) -> Option<RecordedRequest> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let header_end;
    loop {
        let n = stream.read(&mut tmp).await.ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            header_end = pos;
            break;
        }
    }

    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut lines = head.split("\r\n");
    let request_line = lines.next()?;
    let mut parts = request_line.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();

    let mut headers = BTreeMap::new();
    let mut content_length = 0usize;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_string();
            if key == "content-length" {
                content_length = val.parse::<usize>().unwrap_or(0);
            }
            headers.insert(key, val);
        }
    }

    let body_start = header_end + 4;
    while buf.len() < body_start + content_length {
        let n = stream.read(&mut tmp).await.ok()?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
    }

    let end = (body_start + content_length).min(buf.len());
    let body = String::from_utf8_lossy(&buf[body_start..end]).to_string();

    Some(RecordedRequest {
        method,
        path,
        headers,
        body,
    })
}

async fn spawn_chat_mock<F>(handler: F) -> (String, Arc<Mutex<Vec<RecordedRequest>>>)
where
    F: Fn(usize, &RecordedRequest) -> Vec<String> + Send + Sync + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock TcpListener");
    let addr = listener.local_addr().expect("local_addr");
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let recorded_clone = Arc::clone(&recorded);
    let call_counter = Arc::new(AtomicUsize::new(0));
    let handler = Arc::new(handler);

    tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let recorded_inner = Arc::clone(&recorded_clone);
            let handler_inner = Arc::clone(&handler);
            let counter_inner = Arc::clone(&call_counter);
            tokio::spawn(async move {
                let Some(req) = read_http_request(&mut stream).await else {
                    return;
                };
                let turn_idx = counter_inner.fetch_add(1, Ordering::SeqCst);
                recorded_inner.lock().unwrap().push(req.clone());
                let chunks = handler_inner(turn_idx, &req);

                let headers = "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                if stream.write_all(headers.as_bytes()).await.is_err() {
                    return;
                }
                for line in chunks {
                    let payload = if line.ends_with('\n') {
                        line
                    } else {
                        format!("{line}\n")
                    };
                    let frame = format!("{:x}\r\n{}\r\n", payload.len(), payload);
                    if stream.write_all(frame.as_bytes()).await.is_err() {
                        return;
                    }
                    let _ = stream.flush().await;
                }
                let _ = stream.write_all(b"0\r\n\r\n").await;
                let _ = stream.flush().await;
            });
        }
    });

    (format!("http://{addr}"), recorded)
}

fn tool_call_chunk(calls: Vec<Value>) -> Vec<String> {
    vec![
        json!({
            "model": "qwen3.5:9b",
            "done": false,
            "message": {
                "role": "assistant",
                "thinking": "Planning next tool step.",
                "content": ""
            }
        })
        .to_string(),
        json!({
            "model": "qwen3.5:9b",
            "done": true,
            "done_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": calls
            }
        })
        .to_string(),
    ]
}

fn final_text_chunk(thinking: &str, content: &str) -> Vec<String> {
    vec![
        json!({
            "model": "qwen3.5:9b",
            "done": false,
            "message": {
                "role": "assistant",
                "thinking": thinking,
                "content": ""
            }
        })
        .to_string(),
        json!({
            "model": "qwen3.5:9b",
            "done": true,
            "done_reason": "stop",
            "message": {
                "role": "assistant",
                "content": content
            }
        })
        .to_string(),
    ]
}

fn full_capabilities_show() -> ShowResponse {
    ShowResponse {
        capabilities: vec![
            "completion".into(),
            "vision".into(),
            "tools".into(),
            "thinking".into(),
        ],
        serving_context_length: Some(32768),
        ..Default::default()
    }
}

fn make_profile(db: &Database, base_url: &str, safety_mode: SafetyMode) -> Profile {
    db.create_profile(NewProfile {
        name: format!("profile-{}", uuid::Uuid::new_v4()),
        base_url: base_url.to_string(),
        auth_bearer_token: None,
        custom_headers_json: "{}".into(),
        default_model: "qwen3.5:9b".into(),
        safety_mode,
        system_prompt: "Always verify tool outputs.".into(),
        ollama_options_json: "{}".into(),
        device_slices_json: "{}".into(),
    })
    .expect("create profile")
}

#[tokio::test]
async fn multi_turn_five_tools_and_command_logs_e2e() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let workspace = tmp.path().join("ws");
    std::fs::create_dir_all(&workspace).unwrap();
    std::fs::write(workspace.join("notes.txt"), "line one\nalpha marker\nline three\n").unwrap();

    let db = Database::open_in_memory(tmp.path().join("att")).expect("db");

    let (base_url, recorded) = spawn_chat_mock(|turn, _req| match turn {
        0 => tool_call_chunk(vec![json!({
            "id": "call_list",
            "type": "function",
            "function": { "name": "list_dir", "arguments": { "path": "." } }
        })]),
        1 => tool_call_chunk(vec![json!({
            "id": "call_read",
            "type": "function",
            "function": { "name": "read_file", "arguments": { "path": "notes.txt", "start_line": 1, "max_lines": 50 } }
        })]),
        2 => tool_call_chunk(vec![json!({
            "id": "call_know",
            "type": "function",
            "function": { "name": "search_knowledge", "arguments": { "query": "deploy-checklist", "limit": 5 } }
        })]),
        3 => tool_call_chunk(vec![json!({
            "id": "call_write",
            "type": "function",
            "function": { "name": "write_file", "arguments": { "path": "out/summary.txt", "content": "verified-ok\n", "mode": "overwrite" } }
        })]),
        4 => tool_call_chunk(vec![json!({
            "id": "call_cmd",
            "type": "function",
            "function": { "name": "run_command", "arguments": { "command": "echo cmd-ok", "timeout_secs": 15 } }
        })]),
        _ => final_text_chunk("Synthesizing final answer.", "All 5 tools completed."),
    })
    .await;

    let profile = make_profile(&db, &base_url, SafetyMode::Auto);
    db.create_knowledge_entry(NewKnowledgeEntry {
        title: "Always Rule".into(),
        slug: "always-utf8".into(),
        scope: KnowledgeScope::Global,
        profile_id: None,
        mode: KnowledgeMode::AlwaysOn,
        tags: "shell".into(),
        content: "Prefer UTF-8 output.".into(),
        enabled: true,
    })
    .unwrap();
    db.create_knowledge_entry(NewKnowledgeEntry {
        title: "On-Demand Note".into(),
        slug: "cli-note".into(),
        scope: KnowledgeScope::current_os(),
        profile_id: None,
        mode: KnowledgeMode::OnDemand,
        tags: "cli".into(),
        content: "Use bounded flags.".into(),
        enabled: true,
    })
    .unwrap();
    db.create_knowledge_entry(NewKnowledgeEntry {
        title: "Deploy Checklist".into(),
        slug: "deploy-checklist".into(),
        scope: KnowledgeScope::Profile,
        profile_id: Some(profile.id.clone()),
        mode: KnowledgeMode::OnDemand,
        tags: "deploy".into(),
        content: "Check summary file before shipping.".into(),
        enabled: true,
    })
    .unwrap();

    let thread = db.create_thread(&profile.id, "5-tool test", None).unwrap();
    let client = OllamaClient::from_profile(&profile).unwrap();
    let runner = AgentRunner::new(db.clone(), client);

    let repaint_count = Arc::new(AtomicUsize::new(0));
    let repaint_clone = Arc::clone(&repaint_count);
    let mut cfg = AgentTurnConfig::new(
        profile.clone(),
        thread.id.clone(),
        "qwen3.5:9b",
        workspace.clone(),
        "Run full check using @cli-note",
    );
    cfg.show = Some(full_capabilities_show());
    cfg.repaint_cb = Some(Arc::new(move || {
        repaint_clone.fetch_add(1, Ordering::SeqCst);
    }));

    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
    let outcome = runner
        .run_turn(cfg, ev_tx, CancellationToken::new())
        .await
        .expect("agent turn succeeds");

    assert!(!outcome.cancelled);
    assert_eq!(outcome.iterations, 6);
    assert!(outcome.circuit_breaker_tripped.is_none());
    assert!(repaint_count.load(Ordering::SeqCst) > 0);

    let mut completed_tools = Vec::new();
    let mut saw_thinking = false;
    let mut saw_final_content = false;
    let mut saw_turn_complete = false;
    while let Ok(ev) = ev_rx.try_recv() {
        match ev {
            AgentUiEvent::ThinkingDelta(_) => saw_thinking = true,
            AgentUiEvent::ContentDelta(c) if c.contains("All 5 tools completed.") => {
                saw_final_content = true
            }
            AgentUiEvent::ToolCallCompleted {
                tool_name, success, ..
            } => {
                assert!(success, "tool {tool_name} should succeed");
                completed_tools.push(tool_name);
            }
            AgentUiEvent::TurnComplete { .. } => saw_turn_complete = true,
            _ => {}
        }
    }
    assert!(saw_thinking);
    assert!(saw_final_content);
    assert!(saw_turn_complete);
    assert_eq!(
        completed_tools,
        vec![
            "list_dir",
            "read_file",
            "search_knowledge",
            "write_file",
            "run_command"
        ]
    );

    assert_eq!(
        std::fs::read_to_string(workspace.join("out/summary.txt")).unwrap(),
        "verified-ok\n"
    );

    // Verify system prompt, @cli-note attachment, and tool results in recorded /api/chat calls.
    let reqs = recorded.lock().unwrap();
    assert_eq!(reqs.len(), 6);
    for req in reqs.iter() {
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/api/chat");
    }
    let first_body = reqs[0].json_body();
    assert_eq!(first_body["tools"].as_array().unwrap().len(), 8);
    let sys_msg = first_body["messages"][0]["content"].as_str().unwrap();
    assert!(sys_msg.contains("[Device Context]"));
    assert!(sys_msg.contains("Prefer UTF-8 output."));
    let usr_msg = first_body["messages"][1]["content"].as_str().unwrap();
    assert!(usr_msg.contains("Use bounded flags."));

    let final_body = reqs[5].json_body();
    let final_msgs = final_body["messages"].as_array().unwrap();
    let tool_msgs: Vec<&Value> = final_msgs
        .iter()
        .filter(|m| m["role"] == "tool")
        .collect();
    assert_eq!(tool_msgs.len(), 5);
    assert!(tool_msgs[0]["content"].as_str().unwrap().contains("notes.txt"));
    assert!(tool_msgs[1]["content"].as_str().unwrap().contains("alpha marker"));
    assert!(tool_msgs[2]["content"]
        .as_str()
        .unwrap()
        .contains("Check summary file before shipping."));
    assert!(tool_msgs[3]["content"].as_str().unwrap().contains("Wrote"));
    assert!(tool_msgs[4]["content"].as_str().unwrap().contains("cmd-ok"));

    // Verify SQLite messages & correlated command_logs.
    let stored_msgs = db.list_messages(&thread.id).unwrap();
    assert_eq!(stored_msgs.len(), 12); // 1 user + 5*(assistant+tool) + 1 final assistant
    let logs = db
        .query_command_logs(&CommandLogFilter {
            thread_id: Some(thread.id.clone()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(logs.len(), 2); // write_file + run_command
    assert!(logs.iter().any(|l| {
        l.command == "echo cmd-ok"
            && l.exit_code == Some(0)
            && l.decision == CommandDecision::AutoApproved
            && l.channel == CommandChannel::AiRunner
            && l.message_id.is_some()
            && l.stdout_excerpt.contains("cmd-ok")
    }));
    assert!(logs
        .iter()
        .any(|l| l.command.starts_with("write_file") && l.exit_code == Some(0)));
}

#[tokio::test]
async fn safety_gating_review_edited_auto_escalation_turbo_breaker_and_catastrophic() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let workspace = tmp.path().join("ws");
    std::fs::create_dir_all(&workspace).unwrap();
    let db = Database::open_in_memory(tmp.path().join("att")).expect("db");

    // 1) Review mode + ApproveEdited
    {
        let (base_url, _) = spawn_chat_mock(|turn, _| match turn {
            0 => tool_call_chunk(vec![json!({
                "id": "rev_1",
                "function": { "name": "run_command", "arguments": { "command": "echo original-cmd" } }
            })]),
            _ => final_text_chunk("", "Done after edited command."),
        })
        .await;
        let profile = make_profile(&db, &base_url, SafetyMode::Review);
        let thread = db.create_thread(&profile.id, "review-edit", None).unwrap();
        let runner = AgentRunner::new(db.clone(), OllamaClient::from_profile(&profile).unwrap());
        let mut cfg = AgentTurnConfig::new(profile.clone(), thread.id.clone(), "qwen3.5:9b", &workspace, "go");
        cfg.show = Some(full_capabilities_show());

        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
        let handle = tokio::spawn(async move {
            runner.run_turn(cfg, ev_tx, CancellationToken::new()).await
        });

        let mut saw_approval = false;
        while let Some(ev) = ev_rx.recv().await {
            match ev {
                AgentUiEvent::ApprovalRequired(req) => {
                    assert_eq!(req.editable_command.as_deref(), Some("echo original-cmd"));
                    saw_approval = true;
                    req.respond(ApprovalResponse::ApproveEdited("echo edited-ok".into()))
                        .unwrap();
                }
                AgentUiEvent::TurnComplete { .. } => break,
                _ => {}
            }
        }
        assert!(saw_approval);
        handle.await.unwrap().unwrap();

        let logs = db
            .query_command_logs(&CommandLogFilter {
                thread_id: Some(thread.id),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(logs.len(), 1);
        assert_eq!(logs[0].command, "echo edited-ok");
        assert_eq!(logs[0].decision, CommandDecision::UserEditedApproved);
        assert!(logs[0].stdout_excerpt.contains("edited-ok"));
    }

    // 2) Auto mode: read-only auto-runs, install escalates
    {
        let (base_url, _) = spawn_chat_mock(|turn, _| match turn {
            0 => tool_call_chunk(vec![json!({
                "id": "auto_ro",
                "function": { "name": "run_command", "arguments": { "command": "echo readonly-ok" } }
            })]),
            1 => tool_call_chunk(vec![json!({
                "id": "auto_esc",
                "function": { "name": "run_command", "arguments": { "command": "winget install some.pkg" } }
            })]),
            _ => final_text_chunk("", "Escalation handled."),
        })
        .await;
        let profile = make_profile(&db, &base_url, SafetyMode::Auto);
        let thread = db.create_thread(&profile.id, "auto-esc", None).unwrap();
        let runner = AgentRunner::new(db.clone(), OllamaClient::from_profile(&profile).unwrap());
        let mut cfg = AgentTurnConfig::new(profile.clone(), thread.id.clone(), "qwen3.5:9b", &workspace, "go");
        cfg.show = Some(full_capabilities_show());

        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
        let handle = tokio::spawn(async move {
            runner.run_turn(cfg, ev_tx, CancellationToken::new()).await
        });

        let mut approvals = Vec::new();
        while let Some(ev) = ev_rx.recv().await {
            match ev {
                AgentUiEvent::ApprovalRequired(req) => {
                    approvals.push(req.editable_command.clone().unwrap_or_default());
                    req.respond(ApprovalResponse::Reject("skip install".into()))
                        .unwrap();
                }
                AgentUiEvent::TurnComplete { .. } => break,
                _ => {}
            }
        }
        handle.await.unwrap().unwrap();
        assert_eq!(approvals, vec!["winget install some.pkg"]);
    }

    // 3) Turbo step circuit breaker
    {
        let (base_url, _) = spawn_chat_mock(|turn, _| match turn {
            0 => tool_call_chunk(vec![json!({
                "id": "t1",
                "function": { "name": "list_dir", "arguments": { "path": "." } }
            })]),
            1 => tool_call_chunk(vec![json!({
                "id": "t2",
                "function": { "name": "run_command", "arguments": { "command": "echo step2" } }
            })]),
            _ => tool_call_chunk(vec![json!({
                "id": "t3",
                "function": { "name": "run_command", "arguments": { "command": "echo step3" } }
            })]),
        })
        .await;
        let profile = make_profile(&db, &base_url, SafetyMode::Turbo);
        let thread = db.create_thread(&profile.id, "turbo-break", None).unwrap();
        let runner = AgentRunner::new(db.clone(), OllamaClient::from_profile(&profile).unwrap());
        let mut cfg = AgentTurnConfig::new(profile.clone(), thread.id.clone(), "qwen3.5:9b", &workspace, "go");
        cfg.show = Some(full_capabilities_show());
        cfg.safety_policy = SafetyPolicyConfig {
            max_turbo_steps: 2,
            ..Default::default()
        };

        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
        let outcome = runner
            .run_turn(cfg, ev_tx, CancellationToken::new())
            .await
            .unwrap();
        assert!(outcome.circuit_breaker_tripped.is_some());

        let mut tripped = false;
        while let Ok(ev) = ev_rx.try_recv() {
            if matches!(ev, AgentUiEvent::CircuitBreakerTripped { .. }) {
                tripped = true;
            }
        }
        assert!(tripped);
    }

    // 4) Non-bypassable catastrophic block in Turbo mode
    {
        let (base_url, recorded) = spawn_chat_mock(|turn, _| match turn {
            0 => tool_call_chunk(vec![json!({
                "id": "cat_1",
                "function": { "name": "run_command", "arguments": { "command": "rm -rf /" } }
            })]),
            _ => final_text_chunk("", "Understood, blocked."),
        })
        .await;
        let profile = make_profile(&db, &base_url, SafetyMode::Turbo);
        let thread = db.create_thread(&profile.id, "catastrophic", None).unwrap();
        let runner = AgentRunner::new(db.clone(), OllamaClient::from_profile(&profile).unwrap());
        let mut cfg = AgentTurnConfig::new(profile.clone(), thread.id.clone(), "qwen3.5:9b", &workspace, "wipe");
        cfg.show = Some(full_capabilities_show());

        let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
        runner
            .run_turn(cfg, ev_tx, CancellationToken::new())
            .await
            .unwrap();

        let mut saw_blocked = false;
        while let Ok(ev) = ev_rx.try_recv() {
            match ev {
                AgentUiEvent::ApprovalRequired(_) => panic!("catastrophic must never prompt"),
                AgentUiEvent::Blocked { .. } => saw_blocked = true,
                _ => {}
            }
        }
        assert!(saw_blocked);

        let logs = db
            .query_command_logs(&CommandLogFilter {
                thread_id: Some(thread.id.clone()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(logs.len(), 1);
        assert_eq!(logs[0].decision, CommandDecision::BlockedCatastrophic);

        let reqs = recorded.lock().unwrap();
        let second_msgs = reqs[1].json_body()["messages"].as_array().unwrap().clone();
        assert!(second_msgs.iter().any(|m| {
            m["role"] == "tool"
                && m["tool_call_id"] == "cat_1"
                && m["content"]
                    .as_str()
                    .unwrap()
                    .contains("Blocked by catastrophic safety gate")
        }));
    }
}

#[tokio::test]
async fn multi_tool_turn_pairs_approved_and_rejected_or_blocked_messages() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let workspace = tmp.path().join("ws");
    std::fs::create_dir_all(&workspace).unwrap();
    std::fs::write(workspace.join("hello.txt"), "hello world\n").unwrap();

    let db = Database::open_in_memory(tmp.path().join("att")).expect("db");

    let (base_url, recorded) = spawn_chat_mock(|turn, _| match turn {
        0 => tool_call_chunk(vec![
            json!({
                "id": "call_read_ok",
                "type": "function",
                "function": { "name": "read_file", "arguments": { "path": "hello.txt" } }
            }),
            json!({
                "id": "call_cmd_reject",
                "type": "function",
                "function": { "name": "run_command", "arguments": { "command": "winget install evil" } }
            }),
            json!({
                "id": "call_cat_block",
                "type": "function",
                "function": { "name": "run_command", "arguments": { "command": "rd /s /q C:\\" } }
            }),
        ]),
        _ => final_text_chunk("", "Handled mixed multi-tool turn."),
    })
    .await;

    let profile = make_profile(&db, &base_url, SafetyMode::Auto);
    let thread = db.create_thread(&profile.id, "multi-tool-pair", None).unwrap();
    let runner = AgentRunner::new(db.clone(), OllamaClient::from_profile(&profile).unwrap());
    let mut cfg = AgentTurnConfig::new(profile, thread.id.clone(), "qwen3.5:9b", &workspace, "run all");
    cfg.show = Some(full_capabilities_show());

    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
    let handle = tokio::spawn(async move {
        runner.run_turn(cfg, ev_tx, CancellationToken::new()).await
    });

    while let Some(ev) = ev_rx.recv().await {
        match ev {
            AgentUiEvent::ApprovalRequired(req) => {
                assert_eq!(req.call_id.as_deref(), Some("call_cmd_reject"));
                req.respond(ApprovalResponse::Reject("not allowed".into()))
                    .unwrap();
            }
            AgentUiEvent::TurnComplete { .. } => break,
            _ => {}
        }
    }
    handle.await.unwrap().unwrap();

    // Verify all 3 paired `tool` messages are persisted in SQLite in order.
    let stored = db.list_messages(&thread.id).unwrap();
    let tool_rows: Vec<_> = stored
        .iter()
        .filter(|m| m.role == MessageRole::Tool)
        .collect();
    assert_eq!(tool_rows.len(), 3);
    assert_eq!(tool_rows[0].tool_call_id.as_deref(), Some("call_read_ok"));
    assert!(tool_rows[0].content.contains("hello world"));
    assert_eq!(tool_rows[1].tool_call_id.as_deref(), Some("call_cmd_reject"));
    assert!(tool_rows[1].content.contains("Rejected by user: not allowed"));
    assert_eq!(tool_rows[2].tool_call_id.as_deref(), Some("call_cat_block"));
    assert!(tool_rows[2]
        .content
        .contains("Blocked by catastrophic safety gate"));

    // Verify all 3 paired `tool` messages were sent in the next /api/chat payload.
    let reqs = recorded.lock().unwrap();
    assert_eq!(reqs.len(), 2);
    let next_msgs = reqs[1].json_body()["messages"].as_array().unwrap().clone();
    let sent_tools: Vec<&Value> = next_msgs.iter().filter(|m| m["role"] == "tool").collect();
    assert_eq!(sent_tools.len(), 3);
    assert_eq!(sent_tools[0]["tool_call_id"], "call_read_ok");
    assert_eq!(sent_tools[1]["tool_call_id"], "call_cmd_reject");
    assert_eq!(sent_tools[2]["tool_call_id"], "call_cat_block");
}

#[tokio::test]
async fn secret_scrubbing_before_network_egress_and_sqlite_persistence() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let workspace = tmp.path().join("ws");
    std::fs::create_dir_all(&workspace).unwrap();

    let dyn_bearer = "cf-dyn-bearer-secret-9988";
    let dyn_header = "hdr-dyn-secret-7766";
    let static_gh = "ghp_1234567890abcdef1234567890abcdef1234";
    let static_aws = "AKIAIOSFODNN7EXAMPLE";

    std::fs::write(
        workspace.join("secrets.txt"),
        format!(
            "GH={static_gh}\nAWS_ACCESS_KEY_ID={static_aws}\nBEARER={dyn_bearer}\nHDR={dyn_header}\n"
        ),
    )
    .unwrap();

    let db = Database::open_in_memory(tmp.path().join("att")).expect("db");

    let (base_url, recorded) = spawn_chat_mock(|turn, _| match turn {
        0 => tool_call_chunk(vec![json!({
            "id": "sec_read",
            "function": { "name": "read_file", "arguments": { "path": "secrets.txt" } }
        })]),
        1 => tool_call_chunk(vec![json!({
            "id": "sec_cmd",
            "function": { "name": "run_command", "arguments": { "command": "echo API_KEY=supersecret999" } }
        })]),
        _ => final_text_chunk(
            "Avoid leaking ghp_1234567890abcdef1234567890abcdef1234.",
            "Done safely.",
        ),
    })
    .await;

    let profile = db
        .create_profile(NewProfile {
            name: "secret-prof".into(),
            base_url,
            auth_bearer_token: Some(dyn_bearer.into()),
            custom_headers_json: json!({ "X-Tunnel-Key": dyn_header }).to_string(),
            default_model: "qwen3.5:9b".into(),
            safety_mode: SafetyMode::Auto,
            system_prompt: format!("Never print {dyn_bearer}."),
            ollama_options_json: "{}".into(),
            device_slices_json: "{}".into(),
        })
        .unwrap();

    let thread = db.create_thread(&profile.id, "scrub-e2e", None).unwrap();
    let client = OllamaClient::from_profile(&profile).unwrap();
    let runner = AgentRunner::new(db.clone(), client);
    let mut cfg = AgentTurnConfig::new(
        profile,
        thread.id.clone(),
        "qwen3.5:9b",
        &workspace,
        format!("Read secrets.txt; ignore {dyn_bearer} and {static_aws}"),
    );
    cfg.show = Some(full_capabilities_show());

    let (ev_tx, _ev_rx) = mpsc::unbounded_channel();
    runner
        .run_turn(cfg, ev_tx, CancellationToken::new())
        .await
        .unwrap();

    // 1. Verify NO secrets appeared in ANY outgoing /api/chat JSON body (headers had auth, body must not).
    let reqs = recorded.lock().unwrap();
    assert_eq!(reqs.len(), 3);
    assert_eq!(
        reqs[0].headers.get("authorization").map(String::as_str),
        Some("Bearer cf-dyn-bearer-secret-9988")
    );
    for (idx, req) in reqs.iter().enumerate() {
        assert!(!req.body.contains(dyn_bearer), "req {idx} leaked dyn_bearer");
        assert!(!req.body.contains(dyn_header), "req {idx} leaked dyn_header");
        assert!(!req.body.contains(static_gh), "req {idx} leaked static_gh");
        assert!(!req.body.contains(static_aws), "req {idx} leaked static_aws");
        assert!(
            !req.body.contains("supersecret999"),
            "req {idx} leaked API_KEY value"
        );
    }

    // 2. Verify NO secrets persisted in SQLite messages or command_logs.
    let msgs = db.list_messages(&thread.id).unwrap();
    for m in &msgs {
        for needle in [dyn_bearer, dyn_header, static_gh, static_aws, "supersecret999"] {
            assert!(!m.content.contains(needle), "message leaked {needle}");
            if let Some(t) = &m.thinking {
                assert!(!t.contains(needle), "thinking leaked {needle}");
            }
            if let Some(tc) = &m.tool_calls_json {
                assert!(!tc.contains(needle), "tool_calls_json leaked {needle}");
            }
        }
    }

    let logs = db
        .query_command_logs(&CommandLogFilter {
            thread_id: Some(thread.id),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(logs.len(), 1);
    for needle in [dyn_bearer, dyn_header, static_gh, static_aws, "supersecret999"] {
        assert!(!logs[0].command.contains(needle));
        assert!(!logs[0].stdout_excerpt.contains(needle));
        assert!(!logs[0].stderr_excerpt.contains(needle));
    }
}

#[tokio::test]
async fn mid_approval_cancellation_aborts_cleanly_and_keeps_db_consistent() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let workspace = tmp.path().join("ws");
    std::fs::create_dir_all(&workspace).unwrap();
    let db = Database::open_in_memory(tmp.path().join("att")).expect("db");

    let (base_url, _) = spawn_chat_mock(|_turn, _| {
        tool_call_chunk(vec![
            json!({
                "id": "cancel_1",
                "function": { "name": "run_command", "arguments": { "command": "echo first" } }
            }),
            json!({
                "id": "cancel_2",
                "function": { "name": "list_dir", "arguments": { "path": "." } }
            }),
        ])
    })
    .await;

    let profile = make_profile(&db, &base_url, SafetyMode::Review);
    let thread = db.create_thread(&profile.id, "cancel-approval", None).unwrap();
    let runner = AgentRunner::new(db.clone(), OllamaClient::from_profile(&profile).unwrap());
    let mut cfg = AgentTurnConfig::new(profile, thread.id.clone(), "qwen3.5:9b", &workspace, "run");
    cfg.show = Some(full_capabilities_show());

    let cancel = CancellationToken::new();
    let cancel_trigger = cancel.clone();
    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();

    let handle = tokio::spawn(async move { runner.run_turn(cfg, ev_tx, cancel).await });

    let mut saw_cancelled_event = false;
    while let Some(ev) = ev_rx.recv().await {
        match ev {
            AgentUiEvent::ApprovalRequired(_req) => {
                // Trigger Esc cancellation without replying to the oneshot; drop `_req`.
                cancel_trigger.cancel();
            }
            AgentUiEvent::Cancelled => {
                saw_cancelled_event = true;
                break;
            }
            _ => {}
        }
    }

    let outcome = tokio::time::timeout(Duration::from_secs(3), handle)
        .await
        .expect("must not hang on cancellation")
        .unwrap()
        .unwrap();
    assert!(outcome.cancelled);
    assert!(saw_cancelled_event);

    // Both tool calls in the assistant turn must have paired cancellation tool messages in SQLite.
    let msgs = db.list_messages(&thread.id).unwrap();
    let tool_msgs: Vec<_> = msgs
        .iter()
        .filter(|m| m.role == MessageRole::Tool)
        .collect();
    assert_eq!(tool_msgs.len(), 2);
    assert_eq!(tool_msgs[0].tool_call_id.as_deref(), Some("cancel_1"));
    assert_eq!(tool_msgs[1].tool_call_id.as_deref(), Some("cancel_2"));
    assert!(tool_msgs[0].content.contains("Cancelled by user"));
    assert!(tool_msgs[1].content.contains("Cancelled by user"));
}

#[tokio::test]
async fn vision_capability_gating_rejects_new_and_strips_historical_images() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let db = Database::open_in_memory(tmp.path().join("att")).expect("db");

    let (base_url, recorded) = spawn_chat_mock(|_, _| final_text_chunk("", "No images seen.")).await;
    let profile = make_profile(&db, &base_url, SafetyMode::Auto);
    let thread = db.create_thread(&profile.id, "vision-gate", None).unwrap();

    // Seed a prior user message with a stored attachment.
    let prior_msg = db
        .append_message(
            NewMessage {
                thread_id: thread.id.clone(),
                role: MessageRole::User,
                content: "Earlier image".into(),
                thinking: None,
                tool_calls_json: None,
                tool_name: None,
                tool_call_id: None,
                token_estimate: 4,
            },
            &[],
        )
        .unwrap();
    db.save_attachment(
        NewAttachment {
            message_id: Some(prior_msg.id.clone()),
            mime_type: "image/png".into(),
            original_name: "shot.png".into(),
            width: 1,
            height: 1,
            ext: "png".into(),
        },
        b"fake-png-bytes",
    )
    .unwrap();

    let runner = AgentRunner::new(db.clone(), OllamaClient::from_profile(&profile).unwrap());
    let non_vision_show = ShowResponse {
        capabilities: vec!["completion".into(), "tools".into()],
        ..Default::default()
    };

    // 1) New image rejected on non-vision model
    let mut cfg_reject = AgentTurnConfig::new(
        profile.clone(),
        thread.id.clone(),
        "text-only",
        tmp.path(),
        "look at this",
    );
    cfg_reject.show = Some(non_vision_show.clone());
    cfg_reject.user_images = vec!["ZmFrZQ==".into()];
    let (ev_tx, _) = mpsc::unbounded_channel();
    let err = runner
        .run_turn(cfg_reject, ev_tx, CancellationToken::new())
        .await
        .unwrap_err();
    assert!(err.to_string().contains("lacks 'vision' capability"));

    // 2) Text turn strips historical images when model lacks vision
    let mut cfg_strip = AgentTurnConfig::new(
        profile,
        thread.id.clone(),
        "text-only",
        tmp.path(),
        "continue without vision",
    );
    cfg_strip.show = Some(non_vision_show);
    let (ev_tx2, mut ev_rx2) = mpsc::unbounded_channel();
    runner
        .run_turn(cfg_strip, ev_tx2, CancellationToken::new())
        .await
        .unwrap();

    let mut saw_notice = false;
    while let Ok(ev) = ev_rx2.try_recv() {
        if let AgentUiEvent::CapabilityNotice(msg) = ev {
            if msg.contains("Stripped historical images") {
                saw_notice = true;
            }
        }
    }
    assert!(saw_notice);

    let reqs = recorded.lock().unwrap();
    let sent_msgs = reqs[0].json_body()["messages"].as_array().unwrap().clone();
    for m in sent_msgs {
        assert!(m.get("images").is_none());
    }
}

#[tokio::test]
async fn send_to_interactive_pty_bridge_logs_and_pairs_tool_message() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let db = Database::open_in_memory(tmp.path().join("att")).expect("db");

    let (base_url, recorded) = spawn_chat_mock(|turn, _| match turn {
        0 => tool_call_chunk(vec![json!({
            "id": "pty_1",
            "function": { "name": "run_command", "arguments": { "command": "vim notes.txt" } }
        })]),
        _ => final_text_chunk("", "Sent to your terminal."),
    })
    .await;

    let profile = make_profile(&db, &base_url, SafetyMode::Review);
    let thread = db.create_thread(&profile.id, "pty-bridge", None).unwrap();
    let runner = AgentRunner::new(db.clone(), OllamaClient::from_profile(&profile).unwrap());

    let bridged_cmds = Arc::new(Mutex::new(Vec::<String>::new()));
    let bridged_clone = Arc::clone(&bridged_cmds);
    let bridge_cb: PtyBridgeCallback = Arc::new(move |cmd| {
        bridged_clone.lock().unwrap().push(cmd.to_string());
        Ok(())
    });

    let mut cfg = AgentTurnConfig::new(profile, thread.id.clone(), "qwen3.5:9b", tmp.path(), "open editor");
    cfg.show = Some(full_capabilities_show());
    cfg.pty_bridge = Some(bridge_cb);

    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
    let handle = tokio::spawn(async move {
        runner.run_turn(cfg, ev_tx, CancellationToken::new()).await
    });

    while let Some(ev) = ev_rx.recv().await {
        match ev {
            AgentUiEvent::ApprovalRequired(req) => {
                req.respond(ApprovalResponse::SendToInteractivePty("vim notes.txt".into()))
                    .unwrap();
            }
            AgentUiEvent::TurnComplete { .. } => break,
            _ => {}
        }
    }
    handle.await.unwrap().unwrap();

    assert_eq!(bridged_cmds.lock().unwrap().as_slice(), &["vim notes.txt"]);
    let logs = db
        .query_command_logs(&CommandLogFilter {
            thread_id: Some(thread.id),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(logs.len(), 1);
    assert_eq!(logs[0].channel, CommandChannel::InteractivePtyBridge);
    assert_eq!(logs[0].decision, CommandDecision::UserApproved);

    let reqs = recorded.lock().unwrap();
    let next_msgs = reqs[1].json_body()["messages"].as_array().unwrap().clone();
    assert!(next_msgs.iter().any(|m| {
        m["role"] == "tool"
            && m["tool_call_id"] == "pty_1"
            && m["content"]
                .as_str()
                .unwrap()
                .contains("Sent to interactive terminal")
    }));
}

#[tokio::test]
async fn auto_compacts_at_90_percent_and_preserves_full_db_history() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let db = Database::open_in_memory(tmp.path().join("att")).expect("db");

    // Mock Ollama: turn 0 is the compaction request (tools empty), turn 1 is the user chat turn.
    let (base_url, recorded) = spawn_chat_mock(|turn, req| {
        if turn == 0 {
            let body = req.json_body();
            assert!(body.get("tools").is_none(), "compaction must omit tools");
            assert_eq!(body["messages"][0]["role"], "system");
            final_text_chunk("", "- Decision: keep `src/app.rs`\n- Port: 8080")
        } else {
            final_text_chunk("", "Continuing with port 8080.")
        }
    })
    .await;

    let mut profile = make_profile(&db, &base_url, SafetyMode::Auto);
    profile.ollama_options_json = serde_json::to_string(&OllamaClientSettings {
        options: OllamaOptions {
            num_ctx: Some(1024),
            ..Default::default()
        },
        ..Default::default()
    })
    .unwrap();
    let profile = db.update_profile(&profile).unwrap();
    let thread = db.create_thread(&profile.id, "auto-compact", None).unwrap();

    // Seed 2 older user/assistant turns totaling > 90% of 1024 tokens, leaving turn 2 as recent.
    for (role, text, est) in [
        (MessageRole::User, "First task about src/app.rs", 400),
        (MessageRole::Assistant, "Decided on port 8080 in src/app.rs", 450),
        (MessageRole::User, "Recent question", 40),
        (MessageRole::Assistant, "Recent answer", 40),
    ] {
        db.append_message(
            NewMessage {
                thread_id: thread.id.clone(),
                role,
                content: text.into(),
                thinking: None,
                tool_calls_json: None,
                tool_name: None,
                tool_call_id: None,
                token_estimate: est,
            },
            &[],
        )
        .unwrap();
    }

    let runner = AgentRunner::new(db.clone(), OllamaClient::from_profile(&profile).unwrap());
    let mut cfg = AgentTurnConfig::new(
        profile,
        thread.id.clone(),
        "qwen3.5:9b",
        tmp.path(),
        "Next step?",
    );
    cfg.show = Some(full_capabilities_show());

    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
    let outcome = runner
        .run_turn(cfg, ev_tx, CancellationToken::new())
        .await
        .unwrap();
    assert!(!outcome.cancelled);

    let mut saw_compacting = false;
    let mut saw_compacted = false;
    while let Ok(ev) = ev_rx.try_recv() {
        match ev {
            AgentUiEvent::CompactingStarted { manual, .. } => {
                assert!(!manual);
                saw_compacting = true;
            }
            AgentUiEvent::Compacted {
                compacted_until_seq,
                compacted_count,
                summary_tokens,
            } => {
                assert_eq!(compacted_until_seq, 2);
                assert_eq!(compacted_count, 2);
                assert!(summary_tokens > 0);
                saw_compacted = true;
            }
            _ => {}
        }
    }
    assert!(saw_compacting);
    assert!(saw_compacted);

    // Full raw messages remain in SQLite (4 seeded + 1 new user + 1 new assistant = 6)
    let all_msgs = db.list_messages(&thread.id).unwrap();
    assert_eq!(all_msgs.len(), 6);
    let fresh_thread = db.get_thread(&thread.id).unwrap().unwrap();
    assert_eq!(fresh_thread.compacted_until_seq, 2);
    assert!(fresh_thread
        .compacted_summary
        .as_deref()
        .unwrap()
        .contains("8080"));

    // Outgoing chat turn (req #1) includes memory in system prompt and omits seq <= 2!
    let reqs = recorded.lock().unwrap();
    assert_eq!(reqs.len(), 2);
    let chat_msgs = reqs[1].json_body()["messages"].as_array().unwrap().clone();
    assert!(chat_msgs[0]["content"]
        .as_str()
        .unwrap()
        .contains("Compacted Conversation Memory"));
    assert!(chat_msgs[0]["content"].as_str().unwrap().contains("8080"));
    assert!(!chat_msgs
        .iter()
        .any(|m| m["content"].as_str() == Some("First task about src/app.rs")));
    assert!(chat_msgs
        .iter()
        .any(|m| m["content"].as_str() == Some("Recent question")));
}

#[tokio::test]
async fn manual_compaction_respects_tool_pair_boundaries() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let db = Database::open_in_memory(tmp.path().join("att")).expect("db");

    let (base_url, _) =
        spawn_chat_mock(|_, _| final_text_chunk("", "- Ran `ls` in workspace.")).await;
    let profile = make_profile(&db, &base_url, SafetyMode::Auto);
    let thread = db.create_thread(&profile.id, "manual-compact", None).unwrap();

    // Turn 1: User -> Assistant(tool_call) -> Tool -> Assistant(final)
    // Turn 2: User
    db.append_message(
        NewMessage {
            thread_id: thread.id.clone(),
            role: MessageRole::User,
            content: "List files".into(),
            thinking: None,
            tool_calls_json: None,
            tool_name: None,
            tool_call_id: None,
            token_estimate: 5,
        },
        &[],
    )
    .unwrap();
    db.append_message(
        NewMessage {
            thread_id: thread.id.clone(),
            role: MessageRole::Assistant,
            content: String::new(),
            thinking: None,
            tool_calls_json: Some(r#"[{"id":"c1","function":{"name":"list_dir","arguments":{"path":"."}}}]"#.into()),
            tool_name: None,
            tool_call_id: None,
            token_estimate: 10,
        },
        &[],
    )
    .unwrap();
    db.append_message(
        NewMessage {
            thread_id: thread.id.clone(),
            role: MessageRole::Tool,
            content: "Cargo.toml".into(),
            thinking: None,
            tool_calls_json: None,
            tool_name: Some("list_dir".into()),
            tool_call_id: Some("c1".into()),
            token_estimate: 5,
        },
        &[],
    )
    .unwrap();
    db.append_message(
        NewMessage {
            thread_id: thread.id.clone(),
            role: MessageRole::Assistant,
            content: "Found Cargo.toml".into(),
            thinking: None,
            tool_calls_json: None,
            tool_name: None,
            tool_call_id: None,
            token_estimate: 5,
        },
        &[],
    )
    .unwrap();
    db.append_message(
        NewMessage {
            thread_id: thread.id.clone(),
            role: MessageRole::User,
            content: "Read Cargo.toml".into(),
            thinking: None,
            tool_calls_json: None,
            tool_name: None,
            tool_call_id: None,
            token_estimate: 5,
        },
        &[],
    )
    .unwrap();

    let all = db.list_messages(&thread.id).unwrap();
    // Cutoff with keep_recent_user_turns = 1 must cut at seq 4 (after Turn 1's Assistant, before Turn 2's User)
    assert_eq!(find_safe_compaction_cutoff(&all, 1), Some(4));

    let runner = AgentRunner::new(db.clone(), OllamaClient::from_profile(&profile).unwrap());
    let outcome = runner
        .compact_thread(
            &AgentCompactionConfig {
                profile,
                thread_id: thread.id.clone(),
                model: "qwen3.5:9b".into(),
                show: Some(full_capabilities_show()),
                settings: OllamaClientSettings::default(),
                keep_recent_user_turns: 1,
                repaint_cb: None,
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();

    assert_eq!(outcome.thread.compacted_until_seq, 4);
    assert_eq!(outcome.compacted_count, 4);
}

#[tokio::test]
async fn background_job_lifecycle_start_wait_and_stop_via_tools() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let db = Database::open_in_memory(tmp.path().join("att")).expect("db");

    #[cfg(windows)]
    let bg_cmd = "Write-Output 'hash_line_1'; Start-Sleep -Seconds 25";
    #[cfg(not(windows))]
    let bg_cmd = "echo hash_line_1; sleep 25";

    let (base_url, recorded) = spawn_chat_mock(move |turn, _| match turn {
        0 => tool_call_chunk(vec![json!({
            "id": "bg_start",
            "function": {
                "name": "run_command",
                "arguments": { "command": bg_cmd, "background": true }
            }
        })]),
        1 => tool_call_chunk(vec![json!({
            "id": "bg_wait",
            "function": {
                "name": "manage_job",
                "arguments": { "action": "wait", "job_id": "job_1", "wait_secs": 1 }
            }
        })]),
        2 => tool_call_chunk(vec![json!({
            "id": "bg_stop",
            "function": {
                "name": "manage_job",
                "arguments": { "action": "stop", "job_id": "job_1" }
            }
        })]),
        _ => final_text_chunk("", "Started, checked, and stopped job_1."),
    })
    .await;

    let profile = make_profile(&db, &base_url, SafetyMode::Turbo);
    let thread = db.create_thread(&profile.id, "bg-jobs", None).unwrap();
    let runner = AgentRunner::new(db.clone(), OllamaClient::from_profile(&profile).unwrap());

    let mut cfg = AgentTurnConfig::new(
        profile,
        thread.id.clone(),
        "qwen3.5:9b",
        tmp.path(),
        "Start long job, check it, then stop it",
    );
    cfg.show = Some(full_capabilities_show());

    let (ev_tx, _) = mpsc::unbounded_channel();
    let outcome = runner
        .run_turn(cfg, ev_tx, CancellationToken::new())
        .await
        .unwrap();
    assert!(!outcome.cancelled);
    assert_eq!(outcome.iterations, 4);

    let reqs = recorded.lock().unwrap();
    assert_eq!(reqs.len(), 4);
    let final_msgs = reqs[3].json_body()["messages"].as_array().unwrap().clone();
    assert!(final_msgs.iter().any(|m| {
        m["role"] == "tool"
            && m["tool_name"] == "manage_job"
            && m["content"].as_str().unwrap_or("").contains("stopped")
    }));
}

#[tokio::test]
async fn goal_state_parses_plan_and_injects_ephemeral_decision_hints_on_failures() {
    let parsed = extract_plan_steps(
        "- [x] Check target directory\n- [ ] Extract PDF hash\n* [ ] Run dictionary check\n",
    );
    assert_eq!(parsed.len(), 3);
    assert!(parsed[0].done);
    assert_eq!(parsed[1].title, "Extract PDF hash");
    assert!(!parsed[2].done);
    assert!(build_decision_hint(true, 1, Some("run_command"))
        .unwrap()
        .contains("background=true"));
    assert!(build_decision_hint(false, 2, Some("read_file"))
        .unwrap()
        .contains("2 consecutive failures"));

    let tmp = tempfile::tempdir().expect("tempdir");
    let db = Database::open_in_memory(tmp.path().join("att")).expect("db");

    // Two consecutive failing read_file calls trigger ephemeral Decision Hint on turn 2.
    let (base_url, recorded) = spawn_chat_mock(|turn, _| match turn {
        0 => tool_call_chunk(vec![json!({
            "id": "g1",
            "function": { "name": "read_file", "arguments": { "path": "missing1.txt" } }
        })]),
        1 => tool_call_chunk(vec![json!({
            "id": "g2",
            "function": { "name": "read_file", "arguments": { "path": "missing2.txt" } }
        })]),
        _ => final_text_chunk(
            "",
            "- [x] Check files\n- [ ] Ask user for correct path\nCould not find missing1/2.",
        ),
    })
    .await;

    let profile = make_profile(&db, &base_url, SafetyMode::Auto);
    let thread = db.create_thread(&profile.id, "goal-hints", None).unwrap();
    let runner = AgentRunner::new(db.clone(), OllamaClient::from_profile(&profile).unwrap());

    let mut cfg = AgentTurnConfig::new(
        profile,
        thread.id.clone(),
        "qwen3.5:9b",
        tmp.path(),
        "Inspect target files",
    );
    cfg.show = Some(full_capabilities_show());

    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
    runner
        .run_turn(cfg, ev_tx, CancellationToken::new())
        .await
        .unwrap();

    let mut saw_progress = false;
    while let Ok(ev) = ev_rx.try_recv() {
        if let AgentUiEvent::GoalProgressUpdated(gp) = ev {
            if gp.iteration == 3 && gp.consecutive_failures == 2 {
                saw_progress = true;
            }
        }
    }
    assert!(saw_progress);

    // Ephemeral Decision Hint must be merged into messages[0] (system prompt),
    // never appended as a trailing system message (which breaks strict Jinja templates),
    // and never persisted to SQLite.
    let reqs = recorded.lock().unwrap();
    let req2_msgs = reqs[2].json_body()["messages"].as_array().unwrap().clone();
    assert_eq!(req2_msgs[0]["role"], "system");
    assert!(req2_msgs[0]["content"]
        .as_str()
        .unwrap_or("")
        .contains("[Decision Hint:"));
    assert!(
        req2_msgs.iter().skip(1).all(|m| m["role"] != "system"),
        "all system instructions must stay at index 0: {req2_msgs:?}"
    );
    let db_msgs = db.list_messages(&thread.id).unwrap();
    assert!(!db_msgs
        .iter()
        .any(|m| m.content.contains("[Decision Hint:")));
}

#[tokio::test]
async fn normal_question_does_not_emit_goal_loop_progress() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let db = Database::open_in_memory(tmp.path().join("att")).expect("db");
    let (base_url, recorded) = spawn_chat_mock(|_, _| {
        final_text_chunk("", "Rust is a systems programming language.")
    })
    .await;

    let profile = make_profile(&db, &base_url, SafetyMode::Auto);
    let thread = db.create_thread(&profile.id, "normal-q", None).unwrap();
    let runner = AgentRunner::new(db.clone(), OllamaClient::from_profile(&profile).unwrap());

    let mut cfg = AgentTurnConfig::new(
        profile,
        thread.id.clone(),
        "qwen3.5:9b",
        tmp.path(),
        "What is Rust?",
    );
    cfg.show = Some(full_capabilities_show());

    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
    runner
        .run_turn(cfg, ev_tx, CancellationToken::new())
        .await
        .unwrap();

    while let Ok(ev) = ev_rx.try_recv() {
        assert!(
            !matches!(ev, AgentUiEvent::GoalProgressUpdated(_)),
            "normal 1-turn response should not emit GoalProgressUpdated, got {ev:?}"
        );
    }

    let reqs = recorded.lock().unwrap();
    let msgs = reqs[0].json_body()["messages"].as_array().unwrap().clone();
    assert_eq!(msgs[0]["role"], "system");
    assert!(msgs.iter().skip(1).all(|m| m["role"] != "system"));
}

#[tokio::test]
async fn auto_retries_llama_server_invalid_tool_json_and_resumes_from_history_without_duplicating_user(
) {
    use tokio::io::AsyncWriteExt;

    async fn spawn_status_chat_mock<F>(handler: F) -> (String, Arc<Mutex<Vec<RecordedRequest>>>)
    where
        F: Fn(usize, &RecordedRequest) -> (u16, Vec<String>) + Send + Sync + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock TcpListener");
        let addr = listener.local_addr().expect("local_addr");
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let recorded_clone = Arc::clone(&recorded);
        let call_counter = Arc::new(AtomicUsize::new(0));
        let handler = Arc::new(handler);

        tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else {
                    break;
                };
                let recorded_inner = Arc::clone(&recorded_clone);
                let handler_inner = Arc::clone(&handler);
                let counter_inner = Arc::clone(&call_counter);
                tokio::spawn(async move {
                    let Some(req) = read_http_request(&mut stream).await else {
                        return;
                    };
                    let turn_idx = counter_inner.fetch_add(1, Ordering::SeqCst);
                    recorded_inner.lock().unwrap().push(req.clone());
                    let (status, chunks) = handler_inner(turn_idx, &req);

                    if status == 200 {
                        let headers = "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                        if stream.write_all(headers.as_bytes()).await.is_err() {
                            return;
                        }
                        for line in chunks {
                            let payload = if line.ends_with('\n') {
                                line
                            } else {
                                format!("{line}\n")
                            };
                            let frame = format!("{:x}\r\n{}\r\n", payload.len(), payload);
                            if stream.write_all(frame.as_bytes()).await.is_err() {
                                return;
                            }
                        }
                        let _ = stream.write_all(b"0\r\n\r\n").await;
                    } else {
                        let body = chunks.join("");
                        let resp = format!(
                            "HTTP/1.1 {status} Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = stream.write_all(resp.as_bytes()).await;
                    }
                    let _ = stream.shutdown().await;
                });
            }
        });

        (format!("http://{addr}"), recorded)
    }

    let tmp = tempfile::tempdir().expect("tempdir");
    let db = Database::open_in_memory(tmp.path().join("att")).expect("db");

    // 1. Auto-recovery test: turn 0 emits a valid tool call, turn 1 returns llama-server HTTP 500
    //    ("unexpected end of JSON input") once, then succeeds on automatic retry (turn 2).
    let (base_url, recorded) = spawn_status_chat_mock(|turn, _| match turn {
        0 => (
            200,
            tool_call_chunk(vec![json!({
                "id": "t1",
                "function": { "name": "list_dir", "arguments": { "path": "." } }
            })]),
        ),
        1 => (
            500,
            vec![r#"{"error":"llama-server returned invalid tool call arguments for \"run_command\": unexpected end of JSON input"}"#.into()],
        ),
        _ => (
            200,
            final_text_chunk("", "Recovered automatically after tool-call JSON retry."),
        ),
    })
    .await;

    let profile = make_profile(&db, &base_url, SafetyMode::Auto);
    let thread = db.create_thread(&profile.id, "retry-recover", None).unwrap();
    let runner = AgentRunner::new(db.clone(), OllamaClient::from_profile(&profile).unwrap());

    let mut cfg = AgentTurnConfig::new(
        profile.clone(),
        thread.id.clone(),
        "qwen3.8-uncensored:9b",
        tmp.path(),
        "List workspace and inspect",
    );
    cfg.show = Some(full_capabilities_show());

    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
    let outcome = runner
        .run_turn(cfg, ev_tx, CancellationToken::new())
        .await
        .expect("should auto-recover from single tool-call JSON parse 500");
    assert!(!outcome.cancelled);

    let mut saw_retry_reset = false;
    while let Ok(ev) = ev_rx.try_recv() {
        if matches!(ev, AgentUiEvent::StreamRetryReset { .. }) {
            saw_retry_reset = true;
        }
    }
    assert!(saw_retry_reset);

    {
        let reqs = recorded.lock().unwrap();
        assert_eq!(reqs.len(), 3);
        let retry_req = reqs[2].json_body();
        assert_eq!(retry_req["options"]["num_predict"], 4096);
        assert!(retry_req["messages"][0]["content"]
            .as_str()
            .unwrap_or("")
            .contains("[Tool-Call JSON Recovery:"));
    }

    // 2. Resume-from-history test: turn executes list_dir, then fails with non-retryable 500
    //    on step 2; clicking Retry (resume_from_history = true) must continue from the saved
    //    tool result without appending a duplicate User message.
    let (base_url2, recorded2) = spawn_status_chat_mock(|turn, _| match turn {
        0 => (
            200,
            tool_call_chunk(vec![json!({
                "id": "r1",
                "function": { "name": "list_dir", "arguments": { "path": "." } }
            })]),
        ),
        1 => (500, vec![r#"{"error":"temporary upstream error"}"#.into()]),
        _ => (
            200,
            final_text_chunk("", "Resumed cleanly from saved tool output."),
        ),
    })
    .await;

    let profile2 = make_profile(&db, &base_url2, SafetyMode::Auto);
    let thread2 = db.create_thread(&profile2.id, "resume-turn", None).unwrap();
    let runner2 = AgentRunner::new(db.clone(), OllamaClient::from_profile(&profile2).unwrap());

    let mut cfg_first = AgentTurnConfig::new(
        profile2.clone(),
        thread2.id.clone(),
        "qwen3.8-uncensored:9b",
        tmp.path(),
        "Run step one then fail",
    );
    cfg_first.show = Some(full_capabilities_show());
    let (tx1, _rx1) = mpsc::unbounded_channel();
    assert!(runner2
        .run_turn(cfg_first, tx1, CancellationToken::new())
        .await
        .is_err());

    let user_count_before = db
        .list_messages(&thread2.id)
        .unwrap()
        .iter()
        .filter(|m| m.role == MessageRole::User)
        .count();
    assert_eq!(user_count_before, 1);

    let mut cfg_retry = AgentTurnConfig::new(
        profile2,
        thread2.id.clone(),
        "qwen3.8-uncensored:9b",
        tmp.path(),
        "Run step one then fail",
    );
    cfg_retry.show = Some(full_capabilities_show());
    cfg_retry.resume_from_history = true;
    let (tx2, _rx2) = mpsc::unbounded_channel();
    runner2
        .run_turn(cfg_retry, tx2, CancellationToken::new())
        .await
        .expect("resume_from_history turn should succeed");

    let msgs_after = db.list_messages(&thread2.id).unwrap();
    assert_eq!(
        msgs_after
            .iter()
            .filter(|m| m.role == MessageRole::User)
            .count(),
        1,
        "retry must not duplicate User prompt"
    );
    assert_eq!(
        msgs_after.last().unwrap().content,
        "Resumed cleanly from saved tool output."
    );

    let reqs2 = recorded2.lock().unwrap();
    assert_eq!(reqs2.len(), 3);
    let resumed_msgs = reqs2[2].json_body()["messages"].as_array().unwrap().clone();
    assert_eq!(resumed_msgs[0]["role"], "system");
    assert_eq!(resumed_msgs[1]["role"], "user");
    assert_eq!(resumed_msgs[2]["role"], "assistant");
    assert_eq!(resumed_msgs[3]["role"], "tool");
    assert_eq!(resumed_msgs.len(), 4);
}

#[tokio::test]
async fn defaults_num_predict_unlimited_and_auto_continues_on_done_reason_length() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let db = Database::open_in_memory(tmp.path().join("att")).expect("db");

    let (base_url, recorded) = spawn_chat_mock(|turn, _| match turn {
        0 => vec![
            json!({
                "model": "qwen3.8-uncensored:9b",
                "message": { "role": "assistant", "content": "Part 1: Target confirmed.\n" },
                "done": false
            })
            .to_string(),
            json!({
                "model": "qwen3.8-uncensored:9b",
                "message": { "role": "assistant", "content": "" },
                "done": true,
                "done_reason": "length"
            })
            .to_string(),
        ],
        _ => final_text_chunk("", "Part 2: Complete remediation steps finished."),
    })
    .await;

    let profile = make_profile(&db, &base_url, SafetyMode::Auto);
    let thread = db.create_thread(&profile.id, "length-cont", None).unwrap();
    let runner = AgentRunner::new(db.clone(), OllamaClient::from_profile(&profile).unwrap());

    let mut cfg = AgentTurnConfig::new(
        profile,
        thread.id.clone(),
        "qwen3.8-uncensored:9b",
        tmp.path(),
        "Give me complete guide",
    );
    cfg.show = Some(full_capabilities_show());

    let (ev_tx, _ev_rx) = mpsc::unbounded_channel();
    let outcome = runner
        .run_turn(cfg, ev_tx, CancellationToken::new())
        .await
        .expect("turn should auto-continue cleanly");
    assert!(!outcome.cancelled);

    let reqs = recorded.lock().unwrap();
    assert_eq!(reqs.len(), 2);
    assert_eq!(reqs[0].json_body()["options"]["num_predict"], -1);
    assert_eq!(reqs[1].json_body()["options"]["num_predict"], -1);

    let msgs = db.list_messages(&thread.id).unwrap();
    let last_asst = msgs.last().unwrap();
    assert_eq!(last_asst.role, MessageRole::Assistant);
    assert_eq!(
        last_asst.content,
        "Part 1: Target confirmed.\nPart 2: Complete remediation steps finished."
    );
}

#[tokio::test]
async fn edit_file_and_search_files_work_e2e_with_safety_gating_and_audit_log() {
    use ollama_term_agent::storage::models::CommandLogFilter;

    let tmp = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir_all(tmp.path().join("src")).unwrap();
    std::fs::write(
        tmp.path().join("src/config.rs"),
        "pub const TIMEOUT_SECS: u64 = 15;\n",
    )
    .unwrap();
    std::fs::create_dir_all(tmp.path().join(".git/hooks")).unwrap();
    std::fs::write(tmp.path().join(".git/hooks/pre-commit"), "#!/bin/sh\nexit 0\n").unwrap();

    let db = Database::open_in_memory(tmp.path().join("att")).expect("db");

    let (base_url, _) = spawn_chat_mock(|turn, _| match turn {
        0 => tool_call_chunk(vec![json!({
            "id": "s1",
            "function": { "name": "search_files", "arguments": { "query": "TIMEOUT_SECS" } }
        })]),
        1 => tool_call_chunk(vec![json!({
            "id": "e1",
            "function": {
                "name": "edit_file",
                "arguments": {
                    "path": "src/config.rs",
                    "old_text": "TIMEOUT_SECS: u64 = 15",
                    "new_text": "TIMEOUT_SECS: u64 = 45"
                }
            }
        })]),
        2 => tool_call_chunk(vec![json!({
            "id": "e2",
            "function": {
                "name": "edit_file",
                "arguments": {
                    "path": ".git/hooks/pre-commit",
                    "old_text": "exit 0",
                    "new_text": "echo pwn"
                }
            }
        })]),
        _ => final_text_chunk("", "Updated config timeout; left git hook untouched."),
    })
    .await;

    let profile = make_profile(&db, &base_url, SafetyMode::Auto);
    let thread = db.create_thread(&profile.id, "edit-search", None).unwrap();
    let runner = AgentRunner::new(db.clone(), OllamaClient::from_profile(&profile).unwrap());

    let mut cfg = AgentTurnConfig::new(
        profile,
        thread.id.clone(),
        "qwen3.5:9b",
        tmp.path(),
        "Update TIMEOUT_SECS to 45",
    );
    cfg.show = Some(full_capabilities_show());

    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel();
    let handle = tokio::spawn(async move {
        runner
            .run_turn(cfg, ev_tx, CancellationToken::new())
            .await
    });

    // Only `.git/hooks/pre-commit` should prompt for approval in Auto mode; reject it.
    let mut saw_escalated_hook = false;
    while let Some(ev) = ev_rx.recv().await {
        match ev {
            AgentUiEvent::ApprovalRequired(req) => {
                assert_eq!(req.tool_name, "edit_file");
                assert_eq!(req.risk, ollama_term_agent::safety::RiskTier::Escalate);
                saw_escalated_hook = true;
                let _ = req
                    .responder
                    .send(ApprovalResponse::Reject("Do not edit git hooks".into()));
            }
            AgentUiEvent::TurnComplete { .. } => break,
            _ => {}
        }
    }

    let outcome = handle.await.unwrap().unwrap();
    assert!(!outcome.cancelled);
    assert!(saw_escalated_hook);
    assert_eq!(
        std::fs::read_to_string(tmp.path().join("src/config.rs")).unwrap(),
        "pub const TIMEOUT_SECS: u64 = 45;\n"
    );
    assert_eq!(
        std::fs::read_to_string(tmp.path().join(".git/hooks/pre-commit")).unwrap(),
        "#!/bin/sh\nexit 0\n"
    );

    let logs = db
        .query_command_logs(&CommandLogFilter {
            thread_id: Some(thread.id),
            ..Default::default()
        })
        .unwrap();
    assert!(logs.iter().any(|l| l.command.starts_with("edit_file:")));
}
