use serde::de::Deserializer;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::config::DEFAULT_NUM_CTX;

/// Deserialize `null` (or missing) as `T::default()`.
pub fn deserialize_null_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    T: Default + Deserialize<'de>,
    D: Deserializer<'de>,
{
    let opt = Option::<T>::deserialize(deserializer)?;
    Ok(opt.unwrap_or_default())
}

/// Deserialize tool call `arguments` from either a JSON Object OR a string-encoded JSON fallback
/// (common with smaller 9B quantized models).
pub fn deserialize_tool_arguments<'de, D>(deserializer: D) -> Result<Value, D::Error>
where
    D: Deserializer<'de>,
{
    let opt = Option::<Value>::deserialize(deserializer)?;
    match opt {
        None | Some(Value::Null) => Ok(Value::Object(Map::new())),
        Some(Value::String(raw)) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                Ok(Value::Object(Map::new()))
            } else {
                Ok(serde_json::from_str::<Value>(trimmed).unwrap_or(Value::String(raw)))
            }
        }
        Some(other) => Ok(other),
    }
}

fn default_true() -> bool {
    true
}

/// Shared model metadata returned by `/api/tags` and `/api/show`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ModelDetails {
    pub parent_model: Option<String>,
    pub format: Option<String>,
    pub family: Option<String>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub families: Vec<String>,
    pub parameter_size: Option<String>,
    pub quantization_level: Option<String>,
}

/// Response payload from `GET /api/tags`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct TagsResponse {
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub models: Vec<ModelTag>,
}

/// Single model entry in `GET /api/tags`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ModelTag {
    pub name: String,
    pub model: Option<String>,
    pub modified_at: Option<String>,
    pub size: Option<u64>,
    pub digest: Option<String>,
    pub details: Option<ModelDetails>,
}

/// Request payload for `POST /api/show`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShowRequest {
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verbose: Option<bool>,
}

/// Thinking capability descriptor returned by `/api/show`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ThinkingCapability {
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub values: Vec<Value>,
    pub default: Option<Value>,
}

/// Response payload from `POST /api/show`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ShowResponse {
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub capabilities: Vec<String>,
    pub details: Option<ModelDetails>,
    pub model_info: Option<Map<String, Value>>,
    pub serving_context_length: Option<u32>,
    pub thinking: Option<ThinkingCapability>,
    pub parameters: Option<String>,
}

impl ShowResponse {
    /// Whether the model advertises `"vision"` capability.
    pub fn supports_vision(&self) -> bool {
        self.capabilities.iter().any(|c| c == "vision")
    }

    /// Whether the model advertises `"tools"` capability.
    pub fn supports_tools(&self) -> bool {
        self.capabilities.iter().any(|c| c == "tools")
    }

    /// Whether the model advertises `"thinking"` capability or a `thinking` schema block.
    pub fn supports_thinking(&self) -> bool {
        self.capabilities.iter().any(|c| c == "thinking") || self.thinking.is_some()
    }

    /// Effective context window limit, preferring `serving_context_length` (the active server cap)
    /// before falling back to `model_info.*.context_length`.
    pub fn effective_context_limit(&self) -> Option<u32> {
        if let Some(serving) = self.serving_context_length {
            return Some(serving);
        }
        self.model_info.as_ref().and_then(|map| {
            map.iter()
                .find(|(k, _)| k.ends_with(".context_length") || k.as_str() == "context_length")
                .and_then(|(_, v)| v.as_u64())
                .and_then(|v| u32::try_from(v).ok())
        })
    }

    fn prefers_level_think_without_schema(&self) -> bool {
        let is_level_family = |s: &str| {
            let lower = s.trim().to_ascii_lowercase();
            lower.contains("gptoss") || lower.contains("gpt-oss")
        };
        if let Some(d) = &self.details {
            if d.family.as_deref().is_some_and(is_level_family)
                || d.families.iter().any(|f| is_level_family(f))
            {
                return true;
            }
        }
        false
    }

    /// Resolve a requested `think` setting against `/api/show` capabilities and `thinking.values`
    /// to avoid HTTP 400 errors on bool-only, level-only, or non-thinking models.
    pub fn resolve_think(&self, requested: Option<&ThinkValue>) -> Option<ThinkValue> {
        let req = requested?;
        if !self.supports_thinking() {
            return None;
        }
        let Some(cap) = self.thinking.as_ref().filter(|c| !c.values.is_empty()) else {
            // Most Ollama thinking models without explicit `thinking.values` (e.g. Qwen3/3.5,
            // DeepSeek) expect boolean `think: true/false` rather than GPT-OSS string levels.
            if self.prefers_level_think_without_schema() {
                return Some(req.clone());
            }
            return match req {
                ThinkValue::Bool(b) => Some(ThinkValue::Bool(*b)),
                ThinkValue::Level(s) => {
                    let disable = s.eq_ignore_ascii_case("none")
                        || s.eq_ignore_ascii_case("off")
                        || s.eq_ignore_ascii_case("false");
                    Some(ThinkValue::Bool(!disable))
                }
            };
        };

        let allows_bool_val = |b: bool| cap.values.iter().any(|v| v.as_bool() == Some(b));
        let allows_any_bool = cap.values.iter().any(|v| v.is_boolean());
        let allows_str = |s: &str| cap.values.iter().any(|v| v.as_str() == Some(s));

        match req {
            ThinkValue::Bool(b) if allows_bool_val(*b) => Some(ThinkValue::Bool(*b)),
            ThinkValue::Bool(true) if allows_str("medium") => {
                Some(ThinkValue::Level("medium".into()))
            }
            ThinkValue::Bool(false) if allows_str("none") => {
                Some(ThinkValue::Level("none".into()))
            }
            ThinkValue::Level(s) if allows_str(s) => Some(ThinkValue::Level(s.clone())),
            ThinkValue::Level(s) if allows_any_bool => {
                let disable = s.eq_ignore_ascii_case("none")
                    || s.eq_ignore_ascii_case("off")
                    || s.eq_ignore_ascii_case("false");
                if disable && allows_bool_val(false) {
                    Some(ThinkValue::Bool(false))
                } else if !disable && allows_bool_val(true) {
                    Some(ThinkValue::Bool(true))
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}

/// Response payload from `GET /api/ps`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct PsResponse {
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub models: Vec<RunningModel>,
}

/// Single running model entry in `GET /api/ps`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct RunningModel {
    pub name: String,
    pub model: Option<String>,
    pub size: Option<u64>,
    pub size_vram: Option<u64>,
    pub context_length: Option<u32>,
    pub expires_at: Option<String>,
}

/// Function tool definition sent in `ChatRequest.tools`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OllamaToolDefinition {
    #[serde(rename = "type")]
    pub kind: String,
    pub function: OllamaToolFunction,
}

impl OllamaToolDefinition {
    pub fn function(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: Value,
    ) -> Self {
        Self {
            kind: "function".to_string(),
            function: OllamaToolFunction {
                name: name.into(),
                description: description.into(),
                parameters,
            },
        }
    }
}

/// Function metadata inside `OllamaToolDefinition`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OllamaToolFunction {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

/// Tool invocation emitted by an assistant message.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OllamaToolCall {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    pub function: OllamaToolCallFunction,
}

/// Function name and arguments inside an [`OllamaToolCall`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OllamaToolCallFunction {
    pub name: String,
    #[serde(default, deserialize_with = "deserialize_tool_arguments")]
    pub arguments: Value,
}

/// Per-request `think` parameter: boolean or reasoning level (`"low"` | `"medium"` | `"high"`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ThinkValue {
    Bool(bool),
    Level(String),
}

/// Client-side per-request Ollama runtime options (`POST /api/chat` -> `options`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct OllamaOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_ctx: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_predict: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repeat_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,
}

impl OllamaOptions {
    /// Normalize empty `stop` vector to `None`.
    pub fn normalize(&mut self) {
        if let Some(stops) = &self.stop {
            if stops.is_empty() {
                self.stop = None;
            }
        }
    }

    pub fn is_empty(&self) -> bool {
        self.num_ctx.is_none()
            && self.num_predict.is_none()
            && self.temperature.is_none()
            && self.top_p.is_none()
            && self.top_k.is_none()
            && self.repeat_penalty.is_none()
            && self.seed.is_none()
            && self.stop.as_ref().is_none_or(|v| v.is_empty())
    }
}

fn is_empty_options(opts: &OllamaOptions) -> bool {
    opts.is_empty()
}

/// Persisted profile-level client-side Ollama settings (`profiles.ollama_options_json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OllamaClientSettings {
    pub keep_alive: Option<String>,
    pub think: Option<ThinkValue>,
    #[serde(default = "default_true")]
    pub stream: bool,
    pub options: OllamaOptions,
}

impl Default for OllamaClientSettings {
    fn default() -> Self {
        Self {
            keep_alive: None,
            think: None,
            stream: true,
            options: OllamaOptions {
                num_ctx: Some(DEFAULT_NUM_CTX),
                ..Default::default()
            },
        }
    }
}

impl OllamaClientSettings {
    /// Normalize empty/whitespace `keep_alive` and empty `options.stop` vec to `None`.
    pub fn normalize(&mut self) {
        self.keep_alive = self.keep_alive.take().and_then(|s| {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        });
        self.options.normalize();
    }

    /// Return a normalized copy of these settings.
    pub fn normalized(mut self) -> Self {
        self.normalize();
        self
    }
}

/// Single message in `POST /api/chat` request or response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct OllamaChatMessage {
    pub role: String,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<String>,
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "deserialize_null_default"
    )]
    pub images: Vec<String>,
    #[serde(
        default,
        skip_serializing_if = "Vec::is_empty",
        deserialize_with = "deserialize_null_default"
    )]
    pub tool_calls: Vec<OllamaToolCall>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

/// Summary of mutations applied by [`ChatRequest::prepare_for_capabilities`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CapabilityAdjustments {
    pub tools_stripped: bool,
    pub think_adjusted: bool,
    pub images_stripped_messages: usize,
}

/// Request payload for `POST /api/chat`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<OllamaChatMessage>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub tools: Vec<OllamaToolDefinition>,
    pub stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keep_alive: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub think: Option<ThinkValue>,
    #[serde(skip_serializing_if = "is_empty_options", default)]
    pub options: OllamaOptions,
}

impl ChatRequest {
    /// Construct a normalized `ChatRequest` from profile client settings.
    pub fn from_settings(
        model: impl Into<String>,
        messages: Vec<OllamaChatMessage>,
        tools: Vec<OllamaToolDefinition>,
        settings: &OllamaClientSettings,
    ) -> Self {
        let normalized = settings.clone().normalized();
        Self {
            model: model.into(),
            messages,
            tools,
            stream: normalized.stream,
            keep_alive: normalized.keep_alive,
            think: normalized.think,
            options: normalized.options,
        }
    }

    /// Normalize client options and gate `tools`, `think`, and historical `images`
    /// against `/api/show` capabilities before network serialization.
    pub fn prepare_for_capabilities(
        &mut self,
        show: Option<&ShowResponse>,
    ) -> CapabilityAdjustments {
        self.keep_alive = self.keep_alive.take().and_then(|s| {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        });
        self.options.normalize();

        let mut adj = CapabilityAdjustments::default();
        let Some(show) = show else {
            return adj;
        };

        if !show.supports_tools() && !self.tools.is_empty() {
            self.tools.clear();
            adj.tools_stripped = true;
        }

        let resolved_think = show.resolve_think(self.think.as_ref());
        if resolved_think != self.think {
            adj.think_adjusted = true;
            self.think = resolved_think;
        }

        if !show.supports_vision() {
            for msg in &mut self.messages {
                if !msg.images.is_empty() {
                    msg.images.clear();
                    adj.images_stripped_messages += 1;
                }
            }
        }

        adj
    }
}

/// Single chunk returned by streaming NDJSON or non-streaming `POST /api/chat`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ChatStreamChunk {
    pub model: Option<String>,
    pub message: Option<OllamaChatMessage>,
    pub done: bool,
    pub done_reason: Option<String>,
    pub error: Option<String>,
    pub prompt_eval_count: Option<u32>,
    pub eval_count: Option<u32>,
}

/// Accumulated result of a streamed `/api/chat` completion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ChatCompletion {
    pub model: Option<String>,
    pub message: OllamaChatMessage,
    pub done: bool,
    pub done_reason: Option<String>,
    pub prompt_eval_count: Option<u32>,
    pub eval_count: Option<u32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_normalize_empty_keep_alive_and_stop() {
        let mut settings = OllamaClientSettings {
            keep_alive: Some("   ".into()),
            think: Some(ThinkValue::Bool(true)),
            stream: true,
            options: OllamaOptions {
                stop: Some(vec![]),
                ..Default::default()
            },
        };
        settings.normalize();
        assert_eq!(settings.keep_alive, None);
        assert_eq!(settings.options.stop, None);
    }

    #[test]
    fn parses_partial_settings_json_with_defaults() {
        let parsed: OllamaClientSettings =
            serde_json::from_str("{}").expect("parse empty settings json");
        assert!(parsed.stream);
        assert_eq!(parsed.options.num_ctx, Some(DEFAULT_NUM_CTX));
    }

    #[test]
    fn deserializes_null_content_and_object_or_string_tool_arguments() {
        let raw = r#"{
            "model": "qwen3.5:9b",
            "done": true,
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [
                    {
                        "function": {
                            "name": "read_file",
                            "arguments": {"path": "README.md"}
                        }
                    },
                    {
                        "function": {
                            "name": "list_dir",
                            "arguments": "{\"path\": \".\", \"max_entries\": 20}"
                        }
                    }
                ]
            }
        }"#;
        let chunk: ChatStreamChunk = serde_json::from_str(raw).expect("parse chunk");
        let msg = chunk.message.expect("message");
        assert_eq!(msg.content, "");
        assert_eq!(msg.tool_calls.len(), 2);
        assert_eq!(msg.tool_calls[0].function.arguments["path"], "README.md");
        assert_eq!(msg.tool_calls[1].function.arguments["path"], ".");
        assert_eq!(msg.tool_calls[1].function.arguments["max_entries"], 20);
    }

    #[test]
    fn resolves_level_think_to_bool_for_qwen35_without_thinking_values() {
        let qwen_show = ShowResponse {
            capabilities: vec!["completion".into(), "tools".into(), "thinking".into()],
            details: Some(ModelDetails {
                family: Some("qwen35".into()),
                ..Default::default()
            }),
            thinking: None,
            ..Default::default()
        };
        assert_eq!(
            qwen_show.resolve_think(Some(&ThinkValue::Level("medium".into()))),
            Some(ThinkValue::Bool(true))
        );
        assert_eq!(
            qwen_show.resolve_think(Some(&ThinkValue::Level("none".into()))),
            Some(ThinkValue::Bool(false))
        );

        let gptoss_show = ShowResponse {
            capabilities: vec!["completion".into(), "thinking".into()],
            details: Some(ModelDetails {
                family: Some("gptoss".into()),
                ..Default::default()
            }),
            thinking: None,
            ..Default::default()
        };
        assert_eq!(
            gptoss_show.resolve_think(Some(&ThinkValue::Level("medium".into()))),
            Some(ThinkValue::Level("medium".into()))
        );
    }
}
