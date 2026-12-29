use std::collections::BTreeMap;
use std::io::Cursor;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use image::{DynamicImage, GenericImageView, ImageFormat, Rgb, RgbImage};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio_util::sync::CancellationToken;

use ollama_term_agent::config::VISION_MAX_BYTES;
use ollama_term_agent::ollama::budget::{clamp_num_ctx, ContextBudgetInput};
use ollama_term_agent::ollama::types::{
    ChatRequest, OllamaChatMessage, OllamaClientSettings, OllamaOptions, OllamaToolDefinition,
    ShowResponse, ThinkValue, ThinkingCapability,
};
use ollama_term_agent::ollama::vision::{ensure_vision_supported, process_image_bytes};
use ollama_term_agent::ollama::{OllamaClient, OllamaError};
use ollama_term_agent::redaction::{REDACTED_MARKER, REDACTED_SECRET_MARKER};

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

#[derive(Clone)]
enum MockReply {
    Json {
        status: u16,
        body: Value,
    },
    Raw {
        status: u16,
        content_type: &'static str,
        body: String,
    },
    StreamChunks {
        chunks: Vec<(Duration, String)>,
    },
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

async fn spawn_mock_server<F>(handler: F) -> (String, Arc<Mutex<Vec<RecordedRequest>>>)
where
    F: Fn(&RecordedRequest) -> MockReply + Send + Sync + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock TcpListener");
    let addr = listener.local_addr().expect("local_addr");
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let recorded_clone = Arc::clone(&recorded);
    let handler = Arc::new(handler);

    tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let rec = Arc::clone(&recorded_clone);
            let h = Arc::clone(&handler);
            tokio::spawn(async move {
                while let Some(req) = read_http_request(&mut stream).await {
                    rec.lock().unwrap().push(req.clone());
                    match h(&req) {
                        MockReply::Json { status, body } => {
                            let s = serde_json::to_string(&body).unwrap();
                            let resp = format!(
                                "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{s}",
                                s.len()
                            );
                            let _ = stream.write_all(resp.as_bytes()).await;
                        }
                        MockReply::Raw {
                            status,
                            content_type,
                            body,
                        } => {
                            let resp = format!(
                                "HTTP/1.1 {status} ERR\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{body}",
                                body.len()
                            );
                            let _ = stream.write_all(resp.as_bytes()).await;
                        }
                        MockReply::StreamChunks { chunks } => {
                            let head = "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                            if stream.write_all(head.as_bytes()).await.is_err() {
                                break;
                            }
                            for (delay, line) in chunks {
                                if !delay.is_zero() {
                                    tokio::time::sleep(delay).await;
                                }
                                let frame = format!("{:x}\r\n{}\r\n", line.len(), line);
                                if stream.write_all(frame.as_bytes()).await.is_err() {
                                    return;
                                }
                                let _ = stream.flush().await;
                            }
                            let _ = stream.write_all(b"0\r\n\r\n").await;
                            let _ = stream.flush().await;
                            break;
                        }
                    }
                }
            });
        }
    });

    (format!("http://{addr}"), recorded)
}

#[tokio::test]
async fn test_headers_bearer_auth_and_error_secret_scrubbing() {
    let bearer_secret = "tok_live_cf_secret_987654";
    let header_secret = "cf_access_header_secret_xyz";

    let (base_url, recorded) = spawn_mock_server(move |req| {
        if req.path == "/api/ps" {
            MockReply::Raw {
                status: 401,
                content_type: "text/plain",
                body: format!(
                    "Unauthorized: Authorization: Bearer {bearer_secret} header={header_secret}"
                ),
            }
        } else {
            MockReply::Json {
                status: 200,
                body: json!({ "models": [] }),
            }
        }
    })
    .await;

    let mut headers = BTreeMap::new();
    headers.insert(
        "CF-Access-Client-Id".to_string(),
        "client-id-1234".to_string(),
    );
    headers.insert(
        "CF-Access-Client-Secret".to_string(),
        header_secret.to_string(),
    );

    // Also test trailing slash normalization on base_url
    let client = OllamaClient::new(
        &format!("{base_url}/"),
        Some(bearer_secret.to_string()),
        headers,
    )
    .expect("construct client");
    assert_eq!(client.base_url(), base_url);

    let tags = client.tags().await.expect("GET /api/tags succeeds");
    assert!(tags.models.is_empty());

    let reqs = recorded.lock().unwrap().clone();
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].method, "GET");
    assert_eq!(reqs[0].path, "/api/tags");
    assert_eq!(
        reqs[0].headers.get("authorization").map(String::as_str),
        Some("Bearer tok_live_cf_secret_987654")
    );
    assert_eq!(
        reqs[0]
            .headers
            .get("cf-access-client-id")
            .map(String::as_str),
        Some("client-id-1234")
    );
    assert_eq!(
        reqs[0]
            .headers
            .get("cf-access-client-secret")
            .map(String::as_str),
        Some(header_secret)
    );

    // Error returned by /api/ps must scrub dynamic Bearer & header secrets before returning
    let err = client.ps().await.expect_err("401 must error");
    let err_str = err.to_string();
    assert!(!err_str.contains(bearer_secret), "bearer secret leaked: {err_str}");
    assert!(!err_str.contains(header_secret), "header secret leaked: {err_str}");
    assert!(
        err_str.contains(REDACTED_SECRET_MARKER) || err_str.contains(REDACTED_MARKER),
        "expected redaction marker in: {err_str}"
    );
}

#[tokio::test]
async fn test_tags_show_serving_context_resolve_think_and_ps() {
    let (base_url, recorded) = spawn_mock_server(|req| match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/api/tags") => MockReply::Json {
            status: 200,
            body: json!({
                "models": [
                    {
                        "name": "nandhank/qwen3.5-abliterated-truthful:9b",
                        "model": "nandhank/qwen3.5-abliterated-truthful:9b",
                        "size": 6500000000u64,
                        "details": {
                            "family": "qwen35",
                            "families": ["qwen35"],
                            "parameter_size": "9B",
                            "quantization_level": "Q4_K_M"
                        }
                    }
                ]
            }),
        },
        ("POST", "/api/show") => MockReply::Json {
            status: 200,
            body: json!({
                "capabilities": ["completion", "vision", "tools", "thinking"],
                "serving_context_length": 32768,
                "model_info": {
                    "qwen35.context_length": 262144
                },
                "thinking": {
                    "values": [false, true],
                    "default": true
                }
            }),
        },
        ("GET", "/api/ps") => MockReply::Json {
            status: 200,
            body: json!({
                "models": [
                    {
                        "name": "nandhank/qwen3.5-abliterated-truthful:9b",
                        "size": 6500000000u64,
                        "size_vram": 6500000000u64,
                        "context_length": 32768,
                        "expires_at": "2026-12-26T13:00:00Z"
                    }
                ]
            }),
        },
        _ => MockReply::Json {
            status: 404,
            body: json!({ "error": "not found" }),
        },
    })
    .await;

    let client = OllamaClient::new(&base_url, None, BTreeMap::new()).unwrap();
    let tags = client.tags().await.unwrap();
    assert_eq!(tags.models.len(), 1);
    assert_eq!(
        tags.models[0].name,
        "nandhank/qwen3.5-abliterated-truthful:9b"
    );

    let show = client
        .show("nandhank/qwen3.5-abliterated-truthful:9b", Some(false))
        .await
        .unwrap();
    assert!(show.supports_vision());
    assert!(show.supports_tools());
    assert!(show.supports_thinking());
    // Prefer serving_context_length (32768) over model_info.qwen35.context_length (262144)
    assert_eq!(show.effective_context_limit(), Some(32_768));

    // Bool-only model maps "high" -> Bool(true), "none" -> Bool(false), Bool(true) -> Bool(true)
    assert_eq!(
        show.resolve_think(Some(&ThinkValue::Level("high".into()))),
        Some(ThinkValue::Bool(true))
    );
    assert_eq!(
        show.resolve_think(Some(&ThinkValue::Level("none".into()))),
        Some(ThinkValue::Bool(false))
    );
    assert_eq!(
        show.resolve_think(Some(&ThinkValue::Bool(false))),
        Some(ThinkValue::Bool(false))
    );

    // Level-only model maps Bool(true) -> Level("medium") and preserves Level("high")
    let level_show = ShowResponse {
        capabilities: vec!["completion".into(), "thinking".into()],
        thinking: Some(ThinkingCapability {
            values: vec![json!("low"), json!("medium"), json!("high")],
            default: Some(json!("medium")),
        }),
        ..Default::default()
    };
    assert_eq!(
        level_show.resolve_think(Some(&ThinkValue::Bool(true))),
        Some(ThinkValue::Level("medium".into()))
    );
    assert_eq!(
        level_show.resolve_think(Some(&ThinkValue::Level("high".into()))),
        Some(ThinkValue::Level("high".into()))
    );

    // Unsupported model returns None
    let no_think_show = ShowResponse {
        capabilities: vec!["completion".into()],
        ..Default::default()
    };
    assert_eq!(
        no_think_show.resolve_think(Some(&ThinkValue::Level("high".into()))),
        None
    );

    let ps = client.ps().await.unwrap();
    assert_eq!(ps.models.len(), 1);
    assert_eq!(ps.models[0].context_length, Some(32_768));

    let reqs = recorded.lock().unwrap();
    let show_req = reqs.iter().find(|r| r.path == "/api/show").unwrap().json_body();
    assert_eq!(show_req["model"], "nandhank/qwen3.5-abliterated-truthful:9b");
    assert_eq!(show_req["verbose"], false);
}

#[tokio::test]
async fn test_chat_options_null_content_stringified_args_stream_error_and_cancel() {
    let bearer_secret = "secret-stream-bearer-4242";
    let (base_url, recorded) = spawn_mock_server(move |req| {
        let body = req.json_body();
        let last_content = body["messages"]
            .as_array()
            .and_then(|arr| arr.last())
            .and_then(|m| m["content"].as_str())
            .unwrap_or("");

        if body["stream"] == json!(false) {
            MockReply::Json {
                status: 200,
                body: json!({
                    "model": "qwen3.5:9b",
                    "done": true,
                    "done_reason": "stop",
                    "prompt_eval_count": 42,
                    "eval_count": 15,
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "run_command",
                                    "arguments": {"command": "echo hi"}
                                }
                            },
                            {
                                "id": "call_2",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": "{\"path\":\"Cargo.toml\",\"max_lines\":50}"
                                }
                            }
                        ]
                    }
                }),
            }
        } else if last_content == "trigger-error" {
            MockReply::StreamChunks {
                chunks: vec![
                    (
                        Duration::ZERO,
                        json!({"model":"qwen3.5:9b","message":{"role":"assistant","content":"partial "},"done":false}).to_string() + "\n",
                    ),
                    (
                        Duration::ZERO,
                        json!({"error": format!("backend failed with Bearer {bearer_secret}")}).to_string() + "\n",
                    ),
                ],
            }
        } else if last_content == "trigger-cancel" {
            MockReply::StreamChunks {
                chunks: vec![
                    (
                        Duration::ZERO,
                        json!({"model":"qwen3.5:9b","message":{"role":"assistant","content":"first "},"done":false}).to_string() + "\n",
                    ),
                    (
                        Duration::from_secs(5),
                        json!({"model":"qwen3.5:9b","message":{"role":"assistant","content":"late"},"done":true}).to_string() + "\n",
                    ),
                ],
            }
        } else {
            MockReply::StreamChunks {
                chunks: vec![
                    (
                        Duration::ZERO,
                        json!({"model":"qwen3.5:9b","message":{"role":"assistant","content":"","thinking":"step1 "},"done":false}).to_string() + "\n",
                    ),
                    (
                        Duration::ZERO,
                        json!({"model":"qwen3.5:9b","message":{"role":"assistant","content":"Hello "},"done":false}).to_string() + "\n",
                    ),
                    (
                        Duration::ZERO,
                        json!({"model":"qwen3.5:9b","message":{"role":"assistant","content":"world!"},"done":true,"done_reason":"stop","prompt_eval_count":100,"eval_count":20}).to_string() + "\n",
                    ),
                ],
            }
        }
    })
    .await;

    let client = OllamaClient::new(&base_url, Some(bearer_secret.to_string()), BTreeMap::new())
        .unwrap();

    let settings = OllamaClientSettings {
        keep_alive: Some("10m".into()),
        think: Some(ThinkValue::Bool(true)),
        stream: true,
        options: OllamaOptions {
            num_ctx: Some(16_384),
            num_predict: Some(512),
            temperature: Some(0.4),
            top_p: Some(0.9),
            top_k: Some(40),
            repeat_penalty: Some(1.1),
            seed: Some(12345),
            stop: Some(vec!["<|end|>".into()]),
        },
    };

    // 1. Non-streaming chat_once with full options, content: null, and object + stringified tool arguments
    let once_req = ChatRequest::from_settings(
        "qwen3.5:9b",
        vec![OllamaChatMessage {
            role: "user".into(),
            content: "inspect".into(),
            ..Default::default()
        }],
        vec![OllamaToolDefinition::function(
            "run_command",
            "Run command",
            json!({"type":"object"}),
        )],
        &settings,
    );
    let once_resp = client.chat_once(once_req).await.expect("chat_once succeeds");
    let once_msg = once_resp.message.unwrap();
    assert_eq!(once_msg.content, "");
    assert_eq!(once_msg.tool_calls.len(), 2);
    assert_eq!(once_msg.tool_calls[0].function.arguments["command"], "echo hi");
    assert_eq!(once_msg.tool_calls[1].function.arguments["path"], "Cargo.toml");
    assert_eq!(once_msg.tool_calls[1].function.arguments["max_lines"], 50);

    // Verify all 10 client-side settings were serialized on the wire
    {
        let reqs = recorded.lock().unwrap();
        let sent = reqs[0].json_body();
        assert_eq!(sent["stream"], false);
        assert_eq!(sent["keep_alive"], "10m");
        assert_eq!(sent["think"], true);
        assert_eq!(sent["options"]["num_ctx"], 16_384);
        assert_eq!(sent["options"]["num_predict"], 512);
        assert!((sent["options"]["temperature"].as_f64().unwrap() - 0.4).abs() < 1e-5);
        assert!((sent["options"]["top_p"].as_f64().unwrap() - 0.9).abs() < 1e-5);
        assert_eq!(sent["options"]["top_k"], 40);
        assert!((sent["options"]["repeat_penalty"].as_f64().unwrap() - 1.1).abs() < 1e-5);
        assert_eq!(sent["options"]["seed"], 12345);
        assert_eq!(sent["options"]["stop"], json!(["<|end|>"]));
    }

    // 2. Streaming NDJSON chat_stream accumulation
    let stream_req = ChatRequest::from_settings(
        "qwen3.5:9b",
        vec![OllamaChatMessage {
            role: "user".into(),
            content: "hello".into(),
            ..Default::default()
        }],
        vec![],
        &settings,
    );
    let mut chunk_count = 0usize;
    let completion = client
        .chat_stream(stream_req, CancellationToken::new(), |_| {
            chunk_count += 1;
        })
        .await
        .expect("chat_stream succeeds");
    assert_eq!(chunk_count, 3);
    assert!(completion.done);
    assert_eq!(completion.message.content, "Hello world!");
    assert_eq!(completion.message.thinking.as_deref(), Some("step1 "));
    assert_eq!(completion.prompt_eval_count, Some(100));
    assert_eq!(completion.eval_count, Some(20));

    // 3. ChatStreamChunk.error surfacing + scrubbing
    let err_req = ChatRequest::from_settings(
        "qwen3.5:9b",
        vec![OllamaChatMessage {
            role: "user".into(),
            content: "trigger-error".into(),
            ..Default::default()
        }],
        vec![],
        &settings,
    );
    let err = client
        .chat_stream(err_req, CancellationToken::new(), |_| {})
        .await
        .expect_err("stream error must surface");
    let err_msg = err.to_string();
    assert!(!err_msg.contains(bearer_secret), "secret leaked in stream error: {err_msg}");
    assert!(err_msg.contains("backend failed"));

    // 4. CancellationToken stream abort (aborts quickly before 5s chunk arrives)
    let cancel_req = ChatRequest::from_settings(
        "qwen3.5:9b",
        vec![OllamaChatMessage {
            role: "user".into(),
            content: "trigger-cancel".into(),
            ..Default::default()
        }],
        vec![],
        &settings,
    );
    let cancel = CancellationToken::new();
    let cancel_trigger = cancel.clone();
    let start = tokio::time::Instant::now();
    let cancel_res = client
        .chat_stream(cancel_req, cancel, move |chunk| {
            if chunk
                .message
                .as_ref()
                .is_some_and(|m| m.content.contains("first"))
            {
                cancel_trigger.cancel();
            }
        })
        .await;
    assert_eq!(cancel_res, Err(OllamaError::Cancelled));
    assert!(
        start.elapsed() < Duration::from_secs(2),
        "cancellation took too long: {:?}",
        start.elapsed()
    );
}

#[test]
fn test_prepare_for_capabilities_strips_tools_think_images_and_empty_options() {
    let settings = OllamaClientSettings {
        keep_alive: Some("   ".into()),
        think: Some(ThinkValue::Level("high".into())),
        stream: true,
        options: OllamaOptions {
            num_ctx: Some(8192),
            stop: Some(vec![]),
            ..Default::default()
        },
    };
    let mut req = ChatRequest::from_settings(
        "plain-text-model",
        vec![
            OllamaChatMessage {
                role: "user".into(),
                content: "Look at this".into(),
                images: vec!["AAAA".into()],
                ..Default::default()
            },
            OllamaChatMessage {
                role: "user".into(),
                content: "Follow up".into(),
                images: vec!["BBBB".into()],
                ..Default::default()
            },
        ],
        vec![OllamaToolDefinition::function(
            "read_file",
            "Read file",
            json!({"type":"object"}),
        )],
        &settings,
    );

    // Model supports ONLY completion (no tools, no thinking, no vision)
    let limited_show = ShowResponse {
        capabilities: vec!["completion".into()],
        ..Default::default()
    };

    let adj = req.prepare_for_capabilities(Some(&limited_show));
    assert!(adj.tools_stripped);
    assert!(adj.think_adjusted);
    assert_eq!(adj.images_stripped_messages, 2);

    assert!(req.tools.is_empty());
    assert_eq!(req.think, None);
    assert!(req.messages.iter().all(|m| m.images.is_empty()));
    assert_eq!(req.keep_alive, None);
    assert_eq!(req.options.stop, None);

    // Serialized JSON must omit `tools`, `think`, `keep_alive`, `images`, and `stop`
    let json_val = serde_json::to_value(&req).unwrap();
    assert!(json_val.get("tools").is_none());
    assert!(json_val.get("think").is_none());
    assert!(json_val.get("keep_alive").is_none());
    assert!(json_val["options"].get("stop").is_none());
    assert!(json_val["messages"][0].get("images").is_none());
}

#[test]
fn test_vision_resize_raw_base64_and_capability_rejection() {
    // Reject non-vision model
    let no_vision = ShowResponse {
        capabilities: vec!["completion".into(), "tools".into()],
        ..Default::default()
    };
    assert!(ensure_vision_supported(&no_vision).is_err());

    let with_vision = ShowResponse {
        capabilities: vec!["completion".into(), "vision".into()],
        ..Default::default()
    };
    assert!(ensure_vision_supported(&with_vision).is_ok());

    // Build an oversized 2400x1600 (3:2) image
    let mut img = RgbImage::new(2400, 1600);
    for (x, y, px) in img.enumerate_pixels_mut() {
        *px = Rgb([(x % 251) as u8, (y % 251) as u8, ((x ^ y) % 251) as u8]);
    }
    let mut raw_png = Vec::new();
    DynamicImage::ImageRgb8(img)
        .write_to(&mut Cursor::new(&mut raw_png), ImageFormat::Png)
        .expect("encode oversized png");

    let processed = process_image_bytes(&raw_png, None).expect("process oversized image");
    assert!(processed.width <= 1280);
    assert!(processed.height <= 1280);
    assert_eq!(processed.width, 1280);
    assert_eq!(processed.height, 853);
    assert_eq!(processed.mime_type, "image/jpeg");
    assert!(processed.byte_size <= VISION_MAX_BYTES);
    assert!(!processed.base64.starts_with("data:"));

    // Verify decoded base64 matches encoded bytes, SHA-256, and dimensions
    let decoded = STANDARD
        .decode(&processed.base64)
        .expect("valid standard base64");
    assert_eq!(decoded.len(), processed.byte_size);
    assert_eq!(hex::encode(Sha256::digest(&decoded)), processed.sha256);
    let reloaded = image::load_from_memory(&decoded).expect("reload processed image");
    assert_eq!(reloaded.dimensions(), (1280, 853));
}

#[test]
fn test_context_budget_breakdown_and_thresholds() {
    // 80% threshold
    let warn_report = ContextBudgetInput {
        base_system_tokens: 1_000,
        device_context_tokens: 500,
        always_on_rules_tokens: 1_500,
        attached_knowledge_tokens: 1_000,
        tool_schema_tokens: 1_000,
        conversation_history_tokens: 3_000,
        effective_num_ctx: 10_000,
        serving_context_length: Some(32_768),
    }
    .evaluate();
    assert_eq!(warn_report.total_tokens, 8_000);
    assert_eq!(warn_report.remaining_tokens, 2_000);
    assert!((warn_report.utilization - 0.80).abs() < 1e-6);
    assert!(warn_report.warn_high);
    assert!(!warn_report.critical);
    assert!(!warn_report.exceeds_serving_limit);

    // >= 95% critical + exceeds_serving_limit (63_000 / 65_536 = 96.1%)
    let crit_report = ContextBudgetInput {
        base_system_tokens: 10_000,
        device_context_tokens: 2_000,
        always_on_rules_tokens: 5_000,
        attached_knowledge_tokens: 3_000,
        tool_schema_tokens: 2_000,
        conversation_history_tokens: 41_000,
        effective_num_ctx: 65_536,
        serving_context_length: Some(32_768),
    }
    .evaluate();
    assert_eq!(crit_report.total_tokens, 63_000);
    assert!(crit_report.warn_high);
    assert!(crit_report.critical);
    assert!(crit_report.exceeds_serving_limit);

    // clamp_num_ctx respects [1024, max(serving_context_length, 262144)]
    assert_eq!(clamp_num_ctx(256, None), 1_024);
    assert_eq!(clamp_num_ctx(16_384, None), 16_384);
    assert_eq!(clamp_num_ctx(999_999, None), 262_144);
}

#[tokio::test]
async fn test_chat_stream_truncated_eof_without_done_returns_err() {
    let (base_url, _recorded) = spawn_mock_server(|req| {
        let body = req.json_body();
        let last_content = body["messages"]
            .as_array()
            .and_then(|arr| arr.last())
            .and_then(|m| m["content"].as_str())
            .unwrap_or("");

        if last_content == "empty-eof" {
            MockReply::StreamChunks { chunks: vec![] }
        } else {
            // Simulates a truncated NDJSON stream (e.g. trycloudflare tunnel drop)
            // that closes cleanly before emitting a `done: true` chunk.
            MockReply::StreamChunks {
                chunks: vec![(
                    Duration::ZERO,
                    json!({
                        "model": "qwen3.5:9b",
                        "message": {"role": "assistant", "content": "partial truncated reply"},
                        "done": false
                    })
                    .to_string()
                        + "\n",
                )],
            }
        }
    })
    .await;

    let client = OllamaClient::new(&base_url, None, BTreeMap::new()).unwrap();
    let settings = OllamaClientSettings::default();

    let partial_req = ChatRequest::from_settings(
        "qwen3.5:9b",
        vec![OllamaChatMessage {
            role: "user".into(),
            content: "partial-eof".into(),
            ..Default::default()
        }],
        vec![],
        &settings,
    );
    let mut seen_chunks = 0usize;
    let err = client
        .chat_stream(partial_req, CancellationToken::new(), |_| {
            seen_chunks += 1;
        })
        .await
        .expect_err("truncated stream without done=true must return Err");
    assert_eq!(seen_chunks, 1);
    assert!(
        matches!(err, OllamaError::Transport(ref msg) if msg.contains("done=true")),
        "expected Transport error mentioning done=true, got: {err:?}"
    );

    let empty_req = ChatRequest::from_settings(
        "qwen3.5:9b",
        vec![OllamaChatMessage {
            role: "user".into(),
            content: "empty-eof".into(),
            ..Default::default()
        }],
        vec![],
        &settings,
    );
    let empty_err = client
        .chat_stream(empty_req, CancellationToken::new(), |_| {})
        .await
        .expect_err("empty stream without done=true must return Err");
    assert!(
        matches!(empty_err, OllamaError::Transport(ref msg) if msg.contains("done=true")),
        "expected Transport error mentioning done=true on empty stream, got: {empty_err:?}"
    );
}

#[tokio::test]
async fn test_tunnel_retries_on_502_and_503_before_stream_starts() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let tag_attempts = Arc::new(AtomicUsize::new(0));
    let chat_attempts = Arc::new(AtomicUsize::new(0));
    let tag_attempts_srv = Arc::clone(&tag_attempts);
    let chat_attempts_srv = Arc::clone(&chat_attempts);

    let (base_url, _) = spawn_mock_server(move |req| {
        if req.path == "/api/tags" {
            let n = tag_attempts_srv.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                MockReply::Raw {
                    status: 502,
                    content_type: "text/plain",
                    body: "Bad Gateway".into(),
                }
            } else {
                MockReply::Json {
                    status: 200,
                    body: json!({ "models": [{ "name": "qwen3.8:9b" }] }),
                }
            }
        } else if req.path == "/api/chat" {
            let n = chat_attempts_srv.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                MockReply::Raw {
                    status: 503,
                    content_type: "text/plain",
                    body: "Service Unavailable".into(),
                }
            } else {
                MockReply::StreamChunks {
                    chunks: vec![(
                        Duration::ZERO,
                        json!({
                            "model": "qwen3.8:9b",
                            "message": { "role": "assistant", "content": "tunnel ok" },
                            "done": true,
                            "done_reason": "stop"
                        })
                        .to_string()
                            + "\n",
                    )],
                }
            }
        } else {
            MockReply::Json {
                status: 404,
                body: json!({ "error": "not found" }),
            }
        }
    })
    .await;

    let client = OllamaClient::new(&base_url, None, BTreeMap::new()).unwrap();
    let tags = client.tags().await.expect("tags should recover from 502");
    assert_eq!(tags.models.len(), 1);
    assert_eq!(tag_attempts.load(Ordering::SeqCst), 2);

    let req = ChatRequest::from_settings(
        "qwen3.8:9b",
        vec![OllamaChatMessage {
            role: "user".into(),
            content: "ping".into(),
            ..Default::default()
        }],
        vec![],
        &OllamaClientSettings::default(),
    );
    let comp = client
        .chat_stream(req, CancellationToken::new(), |_| {})
        .await
        .expect("chat_stream should recover from pre-stream 503");
    assert_eq!(comp.message.content, "tunnel ok");
    assert_eq!(chat_attempts.load(Ordering::SeqCst), 2);
}
