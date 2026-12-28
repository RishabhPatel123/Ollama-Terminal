use std::collections::BTreeMap;

use tokio_util::sync::CancellationToken;

use ollama_term_agent::ollama::types::{
    ChatRequest, OllamaChatMessage, OllamaClientSettings, OllamaOptions, ThinkValue,
};
use ollama_term_agent::ollama::OllamaClient;

const DEFAULT_LIVE_OLLAMA_URL: &str =
    "https://connected-insurance-incredible-abilities.trycloudflare.com/";

#[tokio::test]
#[ignore = "requires live remote Ollama endpoint (run with --ignored)"]
async fn test_live_ollama_tags_show_ps_and_chat() {
    let url = std::env::var("LIVE_OLLAMA_URL")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_LIVE_OLLAMA_URL.to_string());

    println!("Connecting to live Ollama endpoint: {url}");
    let client = OllamaClient::new(&url, None, BTreeMap::new()).expect("valid LIVE_OLLAMA_URL");

    let tags = client.tags().await.expect("GET /api/tags");
    println!(
        "/api/tags returned {} model(s): {:?}",
        tags.models.len(),
        tags.models.iter().map(|m| &m.name).collect::<Vec<_>>()
    );
    assert!(
        !tags.models.is_empty(),
        "live Ollama endpoint returned zero models"
    );

    let model_name = std::env::var("LIVE_OLLAMA_MODEL")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| tags.models[0].name.clone());

    let show = client
        .show(&model_name, Some(false))
        .await
        .expect("POST /api/show");
    println!(
        "/api/show ({model_name}): capabilities={:?}, serving_context_length={:?}, effective_context_limit={:?}",
        show.capabilities,
        show.serving_context_length,
        show.effective_context_limit()
    );

    let ps = client.ps().await.expect("GET /api/ps");
    println!("/api/ps returned {} running model(s)", ps.models.len());

    let settings = OllamaClientSettings {
        keep_alive: None,
        think: Some(ThinkValue::Bool(false)),
        stream: true,
        options: OllamaOptions {
            num_ctx: Some(8_192),
            num_predict: Some(64),
            temperature: Some(0.1),
            ..Default::default()
        },
    };
    let mut req = ChatRequest::from_settings(
        &model_name,
        vec![OllamaChatMessage {
            role: "user".into(),
            content: "Reply with exactly the word OK.".into(),
            ..Default::default()
        }],
        vec![],
        &settings,
    );
    req.prepare_for_capabilities(Some(&show));

    let completion = client
        .chat_stream(req, CancellationToken::new(), |_chunk| {})
        .await
        .expect("POST /api/chat stream");
    println!(
        "/api/chat ({model_name}) done={}, content={:?}",
        completion.done, completion.message.content
    );
    assert!(completion.done);
    assert!(!completion.message.content.trim().is_empty());
}
