pub mod budget;
pub mod types;
pub mod vision;

use std::collections::BTreeMap;
use std::time::Duration;

use futures_util::TryStreamExt;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue, AUTHORIZATION};
use reqwest::{Client, RequestBuilder, StatusCode, Url};
use serde::de::DeserializeOwned;
use serde::Serialize;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio_util::io::StreamReader;
use tokio_util::sync::CancellationToken;

use crate::config::{
    HTTP_CHAT_HEADERS_TIMEOUT_SECS, HTTP_CONNECT_TIMEOUT_SECS, HTTP_REQUEST_TIMEOUT_SECS,
    HTTP_STREAM_IDLE_TIMEOUT_SECS,
};
use crate::ollama::types::{
    ChatCompletion, ChatRequest, ChatStreamChunk, PsResponse, ShowRequest, ShowResponse,
    TagsResponse,
};
use crate::redaction;
use crate::storage::models::Profile;

/// Errors returned by [`OllamaClient`]. All transport, header, URL, and API error strings
/// are scrubbed via [`redaction::scrub_with_secrets`] prior to construction.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum OllamaError {
    #[error("invalid Ollama base_url: {0}")]
    InvalidUrl(String),
    #[error("invalid HTTP header configuration: {0}")]
    InvalidHeader(String),
    #[error("HTTP transport error: {0}")]
    Transport(String),
    #[error("Ollama HTTP {status} error: {body}")]
    HttpStatus { status: u16, body: String },
    #[error("Ollama API error: {0}")]
    Api(String),
    #[error("response decode error: {0}")]
    Decode(String),
    #[error("request timed out: {0}")]
    Timeout(String),
    #[error("request cancelled")]
    Cancelled,
}

/// Validate and normalize an Ollama `base_url` (`http://` or `https://`, trailing `/` trimmed).
pub fn normalize_base_url(raw: &str) -> Result<String, OllamaError> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return Err(OllamaError::InvalidUrl("base_url cannot be empty".into()));
    }

    let parsed = Url::parse(trimmed)
        .map_err(|e| OllamaError::InvalidUrl(redaction::scrub(&e.to_string())))?;

    match parsed.scheme() {
        "http" | "https" => {}
        other => {
            return Err(OllamaError::InvalidUrl(format!(
                "unsupported URL scheme '{other}' (expected http or https)"
            )));
        }
    }

    if parsed.host_str().is_none() {
        return Err(OllamaError::InvalidUrl("URL must include a host".into()));
    }

    Ok(trimmed.to_string())
}

/// Remote Ollama HTTP client using `reqwest` (`rustls-tls`), Bearer/custom headers,
/// NDJSON streaming with `CancellationToken`, and deterministic secret scrubbing on all errors.
#[derive(Debug, Clone)]
pub struct OllamaClient {
    http: Client,
    base_url: String,
    auth_bearer_token: Option<String>,
    custom_headers: HeaderMap,
    dynamic_secrets: Vec<String>,
    request_timeout: Duration,
    chat_headers_timeout: Duration,
    stream_idle_timeout: Duration,
}

impl OllamaClient {
    /// Construct a new [`OllamaClient`] with normalized `base_url`, optional Bearer token,
    /// and optional custom HTTP headers.
    pub fn new(
        base_url: &str,
        auth_bearer_token: Option<String>,
        custom_headers: BTreeMap<String, String>,
    ) -> Result<Self, OllamaError> {
        let normalized_url = normalize_base_url(base_url)?;

        let auth_bearer_token = auth_bearer_token.and_then(|t| {
            let trimmed = t.trim().to_string();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed)
            }
        });

        let mut dynamic_secrets = Vec::new();
        if let Some(tok) = &auth_bearer_token {
            dynamic_secrets.push(tok.clone());
        }
        for val in custom_headers.values() {
            let trimmed = val.trim();
            if trimmed.len() >= 4 {
                dynamic_secrets.push(trimmed.to_string());
            }
        }
        if let Ok(parsed) = Url::parse(&normalized_url) {
            if let Some(pass) = parsed.password() {
                if !pass.is_empty() {
                    dynamic_secrets.push(pass.to_string());
                }
            }
        }

        let mut header_map = HeaderMap::new();
        for (k, v) in custom_headers {
            let name_trimmed = k.trim();
            if name_trimmed.is_empty() {
                continue;
            }
            let header_name = HeaderName::from_bytes(name_trimmed.as_bytes()).map_err(|e| {
                let msg = format!("invalid header name '{name_trimmed}': {e}");
                OllamaError::InvalidHeader(scrub_with_list(&msg, &dynamic_secrets))
            })?;
            let header_val = HeaderValue::from_str(v.trim()).map_err(|e| {
                let msg = format!("invalid value for header '{name_trimmed}': {e}");
                OllamaError::InvalidHeader(scrub_with_list(&msg, &dynamic_secrets))
            })?;
            header_map.insert(header_name, header_val);
        }

        let http = Client::builder()
            .connect_timeout(Duration::from_secs(HTTP_CONNECT_TIMEOUT_SECS))
            .build()
            .map_err(|e| OllamaError::Transport(scrub_with_list(&e.to_string(), &dynamic_secrets)))?;

        Ok(Self {
            http,
            base_url: normalized_url,
            auth_bearer_token,
            custom_headers: header_map,
            dynamic_secrets,
            request_timeout: Duration::from_secs(HTTP_REQUEST_TIMEOUT_SECS),
            chat_headers_timeout: Duration::from_secs(HTTP_CHAT_HEADERS_TIMEOUT_SECS),
            stream_idle_timeout: Duration::from_secs(HTTP_STREAM_IDLE_TIMEOUT_SECS),
        })
    }

    /// Construct an [`OllamaClient`] from a stored [`Profile`].
    pub fn from_profile(profile: &Profile) -> Result<Self, OllamaError> {
        let headers: BTreeMap<String, String> = if profile.custom_headers_json.trim().is_empty() {
            BTreeMap::new()
        } else {
            serde_json::from_str(&profile.custom_headers_json).map_err(|e| {
                OllamaError::InvalidHeader(redaction::scrub(&format!(
                    "invalid custom_headers_json on profile: {e}"
                )))
            })?
        };
        Self::new(&profile.base_url, profile.auth_bearer_token.clone(), headers)
    }

    /// Override request/headers timeout and streaming idle chunk timeout (primarily for tests).
    pub fn with_timeouts(
        mut self,
        request_timeout: Duration,
        stream_idle_timeout: Duration,
    ) -> Self {
        self.request_timeout = request_timeout;
        self.chat_headers_timeout = request_timeout;
        self.stream_idle_timeout = stream_idle_timeout;
        self
    }

    /// Normalized base URL without trailing `/`.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// Update and validate the `base_url` in place (e.g., when a rotating tunnel URL changes).
    pub fn set_base_url(&mut self, base_url: &str) -> Result<(), OllamaError> {
        self.base_url = normalize_base_url(base_url)?;
        if let Ok(parsed) = Url::parse(&self.base_url) {
            if let Some(pass) = parsed.password() {
                if !pass.is_empty() && !self.dynamic_secrets.iter().any(|s| s == pass) {
                    self.dynamic_secrets.push(pass.to_string());
                }
            }
        }
        Ok(())
    }

    /// Scrub `text` against all static patterns and this client's configured Bearer/custom-header secrets.
    pub fn scrub(&self, text: &str) -> String {
        scrub_with_list(text, &self.dynamic_secrets)
    }

    fn endpoint(&self, path: &str) -> String {
        format!("{}{}", self.base_url, path)
    }

    fn apply_auth_and_headers(&self, mut builder: RequestBuilder) -> RequestBuilder {
        for (name, value) in &self.custom_headers {
            builder = builder.header(name, value);
        }
        if let Some(token) = &self.auth_bearer_token {
            // Explicit Bearer auth overrides any conflicting Authorization header.
            if let Ok(val) = HeaderValue::from_str(&format!("Bearer {token}")) {
                builder = builder.header(AUTHORIZATION, val);
            } else {
                builder = builder.bearer_auth(token);
            }
        }
        builder
    }

    async fn get_json<T: DeserializeOwned>(&self, path: &str) -> Result<T, OllamaError> {
        self.execute_json_with_retry(2, || {
            self.apply_auth_and_headers(self.http.get(self.endpoint(path)))
                .timeout(self.request_timeout)
        })
        .await
    }

    async fn post_json<B: Serialize, T: DeserializeOwned>(
        &self,
        path: &str,
        body: &B,
    ) -> Result<T, OllamaError> {
        self.post_json_with_retries(path, body, 0).await
    }

    async fn post_json_with_retries<B: Serialize, T: DeserializeOwned>(
        &self,
        path: &str,
        body: &B,
        max_retries: usize,
    ) -> Result<T, OllamaError> {
        self.execute_json_with_retry(max_retries, || {
            self.apply_auth_and_headers(self.http.post(self.endpoint(path)))
                .timeout(self.request_timeout)
                .json(body)
        })
        .await
    }

    async fn execute_json_with_retry<F, T>(
        &self,
        max_retries: usize,
        mut make_req: F,
    ) -> Result<T, OllamaError>
    where
        F: FnMut() -> RequestBuilder,
        T: DeserializeOwned,
    {
        let mut attempt = 0usize;
        loop {
            let res = self.execute_json_once(make_req()).await;
            match res {
                Ok(v) => return Ok(v),
                Err(err) if attempt < max_retries && is_retryable_tunnel_error(&err) => {
                    attempt += 1;
                    let backoff_ms = 200 * (attempt as u64);
                    tokio::time::sleep(Duration::from_millis(backoff_ms)).await;
                }
                Err(err) => return Err(err),
            }
        }
    }

    async fn execute_json_once<T: DeserializeOwned>(
        &self,
        req: RequestBuilder,
    ) -> Result<T, OllamaError> {
        let resp = req.send().await.map_err(|e| self.map_reqwest_err(e))?;
        let status = resp.status();
        if !status.is_success() {
            return Err(self.read_error_status(status, resp).await);
        }
        let body = resp.text().await.map_err(|e| self.map_reqwest_err(e))?;
        serde_json::from_str::<T>(&body)
            .map_err(|e| OllamaError::Decode(self.scrub(&e.to_string())))
    }

    fn map_reqwest_err(&self, err: reqwest::Error) -> OllamaError {
        let scrubbed = self.scrub(&format!("{err:#}"));
        if err.is_timeout() {
            OllamaError::Timeout(scrubbed)
        } else {
            OllamaError::Transport(scrubbed)
        }
    }

    async fn read_error_status(&self, status: StatusCode, resp: reqwest::Response) -> OllamaError {
        let raw_body = resp.text().await.unwrap_or_default();
        OllamaError::HttpStatus {
            status: status.as_u16(),
            body: self.scrub(&raw_body),
        }
    }

    /// `GET /api/tags` — list available models on the remote Ollama server.
    pub async fn tags(&self) -> Result<TagsResponse, OllamaError> {
        self.get_json("/api/tags").await
    }

    /// `POST /api/show` — inspect model capabilities, `serving_context_length`, and `thinking` schema.
    pub async fn show(
        &self,
        model: &str,
        verbose: Option<bool>,
    ) -> Result<ShowResponse, OllamaError> {
        let payload = ShowRequest {
            model: model.to_string(),
            verbose,
        };
        self.post_json_with_retries("/api/show", &payload, 2).await
    }

    /// `GET /api/ps` — list currently loaded models and VRAM usage.
    pub async fn ps(&self) -> Result<PsResponse, OllamaError> {
        self.get_json("/api/ps").await
    }

    /// `POST /api/chat` (`stream: false`) — single-shot JSON chat completion.
    pub async fn chat_once(&self, mut req: ChatRequest) -> Result<ChatStreamChunk, OllamaError> {
        req.stream = false;
        let mut chunk: ChatStreamChunk = self.post_json("/api/chat", &req).await?;
        if let Some(err_msg) = &chunk.error {
            return Err(OllamaError::Api(self.scrub(err_msg)));
        }
        if let Some(msg) = &mut chunk.message {
            if msg.thinking.as_deref().unwrap_or("").is_empty() && msg.content.contains("<think>") {
                let mut splitter = InlineThinkSplitter::default();
                let (content_out, thinking_out) = splitter.push(&msg.content, true);
                msg.content = content_out;
                if !thinking_out.is_empty() {
                    msg.thinking = Some(thinking_out);
                }
            }
        }
        Ok(chunk)
    }

    /// `POST /api/chat` (`stream: true`) — streaming NDJSON completion with idle chunk timeout
    /// and cooperative [`CancellationToken`] abort.
    pub async fn chat_stream<F>(
        &self,
        mut req: ChatRequest,
        cancel: CancellationToken,
        mut on_chunk: F,
    ) -> Result<ChatCompletion, OllamaError>
    where
        F: FnMut(&ChatStreamChunk) + Send,
    {
        req.stream = true;
        const MAX_PRE_STREAM_RETRIES: usize = 2;
        let mut pre_attempt = 0usize;
        let resp = loop {
            let request = self
                .apply_auth_and_headers(self.http.post(self.endpoint("/api/chat")))
                .json(&req);

            let send_res = tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    return Err(OllamaError::Cancelled);
                }
                res = tokio::time::timeout(self.chat_headers_timeout, request.send()) => {
                    match res {
                        Ok(Ok(resp)) => Ok(resp),
                        Ok(Err(e)) => Err(self.map_reqwest_err(e)),
                        Err(_) => {
                            Err(OllamaError::Timeout(format!(
                                "chat request timed out after {}s waiting for headers (remote prompt eval or model load may be slow/CPU-only)",
                                self.chat_headers_timeout.as_secs()
                            )))
                        }
                    }
                }
            };

            let err = match send_res {
                Ok(resp) => {
                    let status = resp.status();
                    if status.is_success() {
                        break resp;
                    }
                    self.read_error_status(status, resp).await
                }
                Err(err) => err,
            };

            if pre_attempt < MAX_PRE_STREAM_RETRIES && is_retryable_tunnel_error(&err) {
                pre_attempt += 1;
                let backoff_ms = 250 * (pre_attempt as u64);
                tokio::select! {
                    biased;
                    _ = cancel.cancelled() => {
                        return Err(OllamaError::Cancelled);
                    }
                    _ = tokio::time::sleep(Duration::from_millis(backoff_ms)) => {}
                }
                continue;
            }
            return Err(err);
        };

        let secrets = self.dynamic_secrets.clone();
        let byte_stream = resp.bytes_stream().map_err(move |e| {
            std::io::Error::new(
                std::io::ErrorKind::Other,
                scrub_with_list(&format!("{e:#}"), &secrets),
            )
        });
        let reader = StreamReader::new(byte_stream);
        let mut lines = BufReader::new(reader).lines();

        let mut completion = ChatCompletion::default();
        let mut think_splitter = InlineThinkSplitter::default();

        loop {
            let next_line = tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    return Err(OllamaError::Cancelled);
                }
                res = tokio::time::timeout(self.stream_idle_timeout, lines.next_line()) => {
                    match res {
                        Ok(Ok(line_opt)) => line_opt,
                        Ok(Err(e)) => {
                            return Err(OllamaError::Transport(self.scrub(&e.to_string())));
                        }
                        Err(_) => {
                            return Err(OllamaError::Timeout(format!(
                                "stream idle timeout after {}s",
                                self.stream_idle_timeout.as_secs()
                            )));
                        }
                    }
                }
            };

            let Some(line) = next_line else {
                break;
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }

            let mut chunk: ChatStreamChunk = serde_json::from_str(trimmed)
                .map_err(|e| OllamaError::Decode(self.scrub(&e.to_string())))?;

            if let Some(err_msg) = &chunk.error {
                return Err(OllamaError::Api(self.scrub(err_msg)));
            }

            if let Some(model) = &chunk.model {
                completion.model = Some(model.clone());
            }
            if let Some(msg) = &mut chunk.message {
                if !msg.role.is_empty() {
                    completion.message.role = msg.role.clone();
                }

                let has_native_thinking = msg
                    .thinking
                    .as_deref()
                    .is_some_and(|t| !t.is_empty());

                if has_native_thinking {
                    if let Some(thinking) = &msg.thinking {
                        completion
                            .message
                            .thinking
                            .get_or_insert_with(String::new)
                            .push_str(thinking);
                    }
                    if !msg.content.is_empty() {
                        completion.message.content.push_str(&msg.content);
                    }
                } else if !msg.content.is_empty() || chunk.done {
                    let (clean_content, extracted_thinking) =
                        think_splitter.push(&msg.content, chunk.done);
                    msg.content = clean_content;
                    if !extracted_thinking.is_empty() {
                        msg.thinking = Some(extracted_thinking.clone());
                        completion
                            .message
                            .thinking
                            .get_or_insert_with(String::new)
                            .push_str(&extracted_thinking);
                    }
                    if !msg.content.is_empty() {
                        completion.message.content.push_str(&msg.content);
                    }
                }

                if !msg.tool_calls.is_empty() {
                    completion
                        .message
                        .tool_calls
                        .extend(msg.tool_calls.iter().cloned());
                }
            } else if chunk.done {
                let (clean_content, extracted_thinking) = think_splitter.push("", true);
                if !clean_content.is_empty() || !extracted_thinking.is_empty() {
                    completion.message.content.push_str(&clean_content);
                    if !extracted_thinking.is_empty() {
                        completion
                            .message
                            .thinking
                            .get_or_insert_with(String::new)
                            .push_str(&extracted_thinking);
                    }
                    chunk.message = Some(crate::ollama::types::OllamaChatMessage {
                        role: "assistant".to_string(),
                        content: clean_content,
                        thinking: if extracted_thinking.is_empty() {
                            None
                        } else {
                            Some(extracted_thinking)
                        },
                        ..Default::default()
                    });
                }
            }
            if chunk.done {
                completion.done = true;
            }
            if chunk.done_reason.is_some() {
                completion.done_reason = chunk.done_reason.clone();
            }
            if chunk.prompt_eval_count.is_some() {
                completion.prompt_eval_count = chunk.prompt_eval_count;
            }
            if chunk.eval_count.is_some() {
                completion.eval_count = chunk.eval_count;
            }

            on_chunk(&chunk);

            if chunk.done {
                break;
            }
        }

        if !completion.done {
            return Err(OllamaError::Transport(
                self.scrub("stream ended unexpectedly before done=true"),
            ));
        }

        if completion.message.role.is_empty() {
            completion.message.role = "assistant".to_string();
        }

        Ok(completion)
    }
}

/// Streaming splitter that extracts `<think>...</think>` blocks emitted inside
/// `message.content` when an Ollama model/template does not separate `message.thinking`.
#[derive(Debug, Default)]
pub(crate) struct InlineThinkSplitter {
    in_think: bool,
    pending: String,
}

impl InlineThinkSplitter {
    pub(crate) fn push(&mut self, input: &str, flush: bool) -> (String, String) {
        self.pending.push_str(input);
        let mut content_out = String::new();
        let mut thinking_out = String::new();

        const OPEN_TAG: &str = "<think>";
        const CLOSE_TAG: &str = "</think>";

        loop {
            if self.pending.is_empty() {
                break;
            }
            let tag = if self.in_think { CLOSE_TAG } else { OPEN_TAG };
            if let Some(pos) = self.pending.find(tag) {
                let before = &self.pending[..pos];
                if self.in_think {
                    thinking_out.push_str(before);
                } else {
                    content_out.push_str(before);
                }
                self.pending.drain(..pos + tag.len());
                self.in_think = !self.in_think;
                continue;
            }

            if flush {
                if self.in_think {
                    thinking_out.push_str(&self.pending);
                } else {
                    content_out.push_str(&self.pending);
                }
                self.pending.clear();
                break;
            }

            // Hold back only a trailing partial prefix of `<think>` or `</think>`.
            let hold = trailing_tag_prefix_len(&self.pending, tag);
            let split_at = self.pending.len() - hold;
            if split_at > 0 {
                let ready = &self.pending[..split_at];
                if self.in_think {
                    thinking_out.push_str(ready);
                } else {
                    content_out.push_str(ready);
                }
                self.pending.drain(..split_at);
            }
            break;
        }

        (content_out, thinking_out)
    }
}

fn trailing_tag_prefix_len(text: &str, tag: &str) -> usize {
    let max_check = text.len().min(tag.len().saturating_sub(1));
    for len in (1..=max_check).rev() {
        let start = text.len() - len;
        if text.is_char_boundary(start) && tag.starts_with(&text[start..]) {
            return len;
        }
    }
    0
}

fn is_retryable_tunnel_error(err: &OllamaError) -> bool {
    match err {
        OllamaError::Transport(_) => true,
        OllamaError::HttpStatus { status, .. } => matches!(*status, 502 | 503 | 504),
        _ => false,
    }
}

fn scrub_with_list(input: &str, secrets: &[String]) -> String {
    if secrets.is_empty() {
        return redaction::scrub(input);
    }
    let refs: Vec<&str> = secrets.iter().map(String::as_str).collect();
    redaction::scrub_with_secrets(input, &refs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_and_validates_base_urls() {
        assert_eq!(
            normalize_base_url("  https://abc.trycloudflare.com///  ").unwrap(),
            "https://abc.trycloudflare.com"
        );
        assert_eq!(
            normalize_base_url("http://127.0.0.1:11434/").unwrap(),
            "http://127.0.0.1:11434"
        );
        assert!(normalize_base_url("").is_err());
        assert!(normalize_base_url("ftp://example.com").is_err());
        assert!(normalize_base_url("not-a-url").is_err());
    }

    #[test]
    fn inline_think_splitter_handles_split_tags_and_utf8() {
        let mut s = InlineThinkSplitter::default();
        let (c1, t1) = s.push("Hi <thi", false);
        assert_eq!(c1, "Hi ");
        assert_eq!(t1, "");

        let (c2, t2) = s.push("nk>step 1 👋</th", false);
        assert_eq!(c2, "");
        assert_eq!(t2, "step 1 👋");

        let (c3, t3) = s.push("ink>\nAnswer", true);
        assert_eq!(c3, "\nAnswer");
        assert_eq!(t3, "");
    }

    #[test]
    fn classifies_retryable_tunnel_errors_correctly() {
        assert!(is_retryable_tunnel_error(&OllamaError::Transport("reset".into())));
        assert!(is_retryable_tunnel_error(&OllamaError::HttpStatus {
            status: 502,
            body: "Bad Gateway".into()
        }));
        assert!(is_retryable_tunnel_error(&OllamaError::HttpStatus {
            status: 504,
            body: "Gateway Timeout".into()
        }));
        assert!(!is_retryable_tunnel_error(&OllamaError::HttpStatus {
            status: 401,
            body: "Unauthorized".into()
        }));
        assert!(!is_retryable_tunnel_error(&OllamaError::Timeout("timed out".into())));
    }
}
