pub mod prompt;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context};
use serde_json::Value;
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use crate::config::MAX_AGENT_TURN_DEPTH;
use crate::device::DeviceSliceConfig;
use crate::exec::pty::RepaintCallback;
use crate::exec::{JobManager, JobSnapshot, JobStatus};
use crate::ollama::budget::{clamp_num_ctx, estimate_text_tokens, ContextBudgetReport};
use crate::ollama::types::{
    ChatRequest, OllamaChatMessage, OllamaClientSettings, OllamaToolCall, OllamaToolCallFunction,
    ShowResponse, ThinkValue,
};
use crate::ollama::{OllamaClient, OllamaError};
use crate::redaction;
use crate::safety::{
    classify_command, RiskTier, SafetyDecision, SafetyEngine, SafetyPolicyConfig,
};
use crate::storage::models::{
    CommandChannel, CommandDecision, Message, MessageRole, NewCommandLog, NewMessage, Profile,
    Thread,
};
use crate::storage::Database;
use crate::tools::fs_tools::resolve_tool_path;
use crate::tools::{ParsedToolCall, ToolDispatcher, ToolExecutionContext, ToolRegistry};

use prompt::{format_user_message_with_knowledge, SystemPromptComposer};

/// Callback invoked when the user approves a command via *Run in Interactive Terminal*.
pub type PtyBridgeCallback = Arc<dyn Fn(&str) -> anyhow::Result<()> + Send + Sync>;

/// User response to an [`ApprovalRequest`] sent over a `oneshot` channel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApprovalResponse {
    Approve,
    ApproveEdited(String),
    Reject(String),
    SendToInteractivePty(String),
}

/// Interactive approval prompt payload emitted by [`AgentRunner`].
#[derive(Debug)]
pub struct ApprovalRequest {
    pub call_id: Option<String>,
    pub tool_name: String,
    pub arguments: Value,
    pub reason: String,
    pub risk: RiskTier,
    pub editable_command: Option<String>,
    pub diff_preview: Option<String>,
    pub responder: oneshot::Sender<ApprovalResponse>,
}

impl ApprovalRequest {
    /// Deliver the user's decision back to the paused agent loop.
    pub fn respond(self, response: ApprovalResponse) -> Result<(), ApprovalResponse> {
        self.responder.send(response)
    }
}

/// Step parsed from an assistant `[PLAN]` / markdown task checklist (`- [ ]` / `- [x]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoalStep {
    pub title: String,
    pub done: bool,
}

/// Live goal & self-decision loop progress emitted during [`AgentRunner::run_turn`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GoalProgress {
    pub iteration: usize,
    pub max_iterations: usize,
    pub total_steps: usize,
    pub consecutive_failures: usize,
    pub active_jobs: usize,
    pub plan_steps: Vec<GoalStep>,
    pub decision_hint: Option<String>,
}

/// Events streamed from [`AgentRunner::run_turn`] to the UI / caller.
#[derive(Debug)]
pub enum AgentUiEvent {
    ThinkingDelta(String),
    ContentDelta(String),
    ToolCallStarted {
        call_id: Option<String>,
        tool_name: String,
        arguments: Value,
    },
    ToolCallCompleted {
        call_id: Option<String>,
        tool_name: String,
        success: bool,
        output: String,
        decision: Option<CommandDecision>,
    },
    ApprovalRequired(ApprovalRequest),
    CircuitBreakerTripped {
        reason: String,
    },
    Blocked {
        tool_name: String,
        reason: String,
    },
    CapabilityNotice(String),
    CompactingStarted {
        manual: bool,
        utilization_pct: u32,
    },
    Compacted {
        compacted_until_seq: i64,
        compacted_count: usize,
        summary_tokens: u32,
    },
    BudgetUpdated(ContextBudgetReport),
    GoalProgressUpdated(GoalProgress),
    JobsUpdated(Vec<JobSnapshot>),
    StreamRetryReset {
        notice: String,
    },
    TurnComplete {
        assistant_message_id: Option<String>,
        total_steps: usize,
    },
    Cancelled,
    Error(String),
}

/// Configuration for a single user-initiated multi-turn agent run.
#[derive(Clone)]
pub struct AgentTurnConfig {
    pub profile: Profile,
    pub thread_id: String,
    pub model: String,
    pub show: Option<ShowResponse>,
    pub cwd: PathBuf,
    pub settings: OllamaClientSettings,
    pub safety_policy: SafetyPolicyConfig,
    pub device_slices: DeviceSliceConfig,
    pub user_text: String,
    /// Raw base64 images attached to the new user message (no `data:` URI prefix).
    pub user_images: Vec<String>,
    /// When true, resumes from existing uncompacted thread history without appending a duplicate user prompt.
    pub resume_from_history: bool,
    pub tools_enabled: bool,
    pub max_turn_depth: usize,
    pub pty_bridge: Option<PtyBridgeCallback>,
    pub repaint_cb: Option<RepaintCallback>,
}

impl AgentTurnConfig {
    pub fn new(
        profile: Profile,
        thread_id: impl Into<String>,
        model: impl Into<String>,
        cwd: impl Into<PathBuf>,
        user_text: impl Into<String>,
    ) -> Self {
        let settings = serde_json::from_str::<OllamaClientSettings>(&profile.ollama_options_json)
            .unwrap_or_default();
        let device_slices = serde_json::from_str::<DeviceSliceConfig>(&profile.device_slices_json)
            .unwrap_or_default();
        Self {
            profile,
            thread_id: thread_id.into(),
            model: model.into(),
            show: None,
            cwd: cwd.into(),
            settings,
            safety_policy: SafetyPolicyConfig::default(),
            device_slices,
            user_text: user_text.into(),
            user_images: Vec::new(),
            resume_from_history: false,
            tools_enabled: true,
            max_turn_depth: MAX_AGENT_TURN_DEPTH,
            pty_bridge: None,
            repaint_cb: None,
        }
    }
}

/// Summary returned when [`AgentRunner::run_turn`] completes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentTurnOutcome {
    pub user_message_id: String,
    pub final_assistant_message_id: Option<String>,
    pub iterations: usize,
    pub cancelled: bool,
    pub circuit_breaker_tripped: Option<String>,
}

/// Configuration for manually compacting a thread's conversation history into memory.
#[derive(Clone)]
pub struct AgentCompactionConfig {
    pub profile: Profile,
    pub thread_id: String,
    pub model: String,
    pub show: Option<ShowResponse>,
    pub settings: OllamaClientSettings,
    pub keep_recent_user_turns: usize,
    pub repaint_cb: Option<RepaintCallback>,
}

/// Summary returned when [`AgentRunner::compact_thread`] succeeds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactionOutcome {
    pub thread: Thread,
    pub compacted_count: usize,
    pub summary_tokens: u32,
}

/// Multi-turn tool-calling agent orchestrator.
#[derive(Clone)]
pub struct AgentRunner {
    db: Database,
    client: OllamaClient,
    dispatcher: ToolDispatcher,
    composer: SystemPromptComposer,
}

impl AgentRunner {
    pub fn new(db: Database, client: OllamaClient) -> Self {
        let dispatcher = ToolDispatcher::new(db.clone());
        Self {
            db,
            client,
            dispatcher,
            composer: SystemPromptComposer::new(),
        }
    }

    pub fn with_jobs(db: Database, client: OllamaClient, jobs: JobManager) -> Self {
        let dispatcher = ToolDispatcher::with_jobs(db.clone(), jobs);
        Self {
            db,
            client,
            dispatcher,
            composer: SystemPromptComposer::new(),
        }
    }

    pub fn jobs(&self) -> &JobManager {
        self.dispatcher.jobs()
    }

    pub fn with_dispatcher(db: Database, client: OllamaClient, dispatcher: ToolDispatcher) -> Self {
        Self {
            db,
            client,
            dispatcher,
            composer: SystemPromptComposer::new(),
        }
    }

    /// Execute one user turn (potentially spanning multiple assistant/tool-call iterations).
    pub async fn run_turn(
        &self,
        config: AgentTurnConfig,
        event_tx: mpsc::UnboundedSender<AgentUiEvent>,
        cancel: CancellationToken,
    ) -> anyhow::Result<AgentTurnOutcome> {
        let dynamic_secrets = config.profile.dynamic_secrets();
        let secret_refs: Vec<&str> = dynamic_secrets.iter().map(String::as_str).collect();
        let repaint = || {
            if let Some(cb) = &config.repaint_cb {
                cb();
            }
        };
        let emit = |ev: AgentUiEvent| {
            let _ = event_tx.send(ev);
            repaint();
        };

        // Enforce vision capability gate on new images before persisting or hitting network.
        if !config.user_images.is_empty() {
            if let Some(show) = &config.show {
                if !show.supports_vision() {
                    let msg = format!(
                        "Model '{}' lacks 'vision' capability; cannot send {} image attachment(s).",
                        config.model,
                        config.user_images.len()
                    );
                    emit(AgentUiEvent::Error(msg.clone()));
                    bail!("{msg}");
                }
            }
        }

        if cancel.is_cancelled() {
            emit(AgentUiEvent::Cancelled);
            bail!("turn cancelled before start");
        }

        // Load existing thread metadata and history.
        let mut thread_state = self
            .db
            .get_thread_async(config.thread_id.clone())
            .await?;
        let thread_id_for_load = config.thread_id.clone();
        let history = self
            .db
            .with_conn_async(move |conn| {
                let mut stmt = conn.prepare(
                    "SELECT id, thread_id, seq, role, content, thinking,
                            tool_calls_json, tool_name, tool_call_id, token_estimate, created_at
                     FROM messages
                     WHERE thread_id = ?1
                     ORDER BY seq ASC",
                )?;
                let rows = stmt
                    .query_map(rusqlite::params![thread_id_for_load], |row| {
                        use std::str::FromStr;
                        let role_str: String = row.get(3)?;
                        let role = MessageRole::from_str(&role_str).map_err(|e| {
                            rusqlite::Error::FromSqlConversionFailure(
                                3,
                                rusqlite::types::Type::Text,
                                e.into(),
                            )
                        })?;
                        Ok(Message {
                            id: row.get(0)?,
                            thread_id: row.get(1)?,
                            seq: row.get(2)?,
                            role,
                            content: row.get(4)?,
                            thinking: row.get(5)?,
                            tool_calls_json: row.get(6)?,
                            tool_name: row.get(7)?,
                            tool_call_id: row.get(8)?,
                            token_estimate: row.get(9)?,
                            created_at: row.get(10)?,
                        })
                    })?
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(rows)
            })
            .await?;

        // Compose system prompt + redacted DeviceContext + Always-On rules + @slug knowledge.
        let composed = self
            .composer
            .compose(
                &self.db,
                &config.profile,
                &config.cwd,
                &config.device_slices,
                &config.user_text,
                &dynamic_secrets,
            )
            .await?;

        let tools_enabled = config.tools_enabled
            && config
                .show
                .as_ref()
                .map_or(true, |s| s.supports_tools());
        let mut compacted_until_seq = thread_state
            .as_ref()
            .map_or(0, |t| t.compacted_until_seq);
        let mut compacted_token_est = thread_state
            .as_ref()
            .map_or(0, |t| t.compacted_token_estimate);
        let can_resume_existing = config.resume_from_history
            && history.iter().any(|m| {
                m.seq > compacted_until_seq && matches!(m.role, MessageRole::User | MessageRole::Tool)
            });
        let budget_user_text = if can_resume_existing {
            ""
        } else {
            config.user_text.as_str()
        };

        let mut budget_report = composed
            .budget_input_with_compaction(
                &history,
                compacted_until_seq,
                compacted_token_est,
                budget_user_text,
                &config.settings,
                config.show.as_ref(),
                tools_enabled,
            )
            .evaluate();
        emit(AgentUiEvent::BudgetUpdated(budget_report));

        // Auto-compact conversation memory when context reaches >= 90%.
        if budget_report.auto_compact_needed {
            let uncompacted_count = history
                .iter()
                .filter(|m| m.seq > compacted_until_seq)
                .count();
            if uncompacted_count > 0 {
                let utilization_pct = (budget_report.utilization * 100.0).round() as u32;
                emit(AgentUiEvent::CompactingStarted {
                    manual: false,
                    utilization_pct,
                });

                let compact_cfg = AgentCompactionConfig {
                    profile: config.profile.clone(),
                    thread_id: config.thread_id.clone(),
                    model: config.model.clone(),
                    show: config.show.clone(),
                    settings: config.settings.clone(),
                    keep_recent_user_turns: 1,
                    repaint_cb: config.repaint_cb.clone(),
                };
                match self.compact_thread(&compact_cfg, cancel.clone()).await {
                    Ok(outcome) => {
                        compacted_until_seq = outcome.thread.compacted_until_seq;
                        compacted_token_est = outcome.thread.compacted_token_estimate;
                        thread_state = Some(outcome.thread);
                        emit(AgentUiEvent::Compacted {
                            compacted_until_seq,
                            compacted_count: outcome.compacted_count,
                            summary_tokens: outcome.summary_tokens,
                        });
                        budget_report = composed
                            .budget_input_with_compaction(
                                &history,
                                compacted_until_seq,
                                compacted_token_est,
                                budget_user_text,
                                &config.settings,
                                config.show.as_ref(),
                                tools_enabled,
                            )
                            .evaluate();
                        emit(AgentUiEvent::BudgetUpdated(budget_report));
                    }
                    Err(err) => {
                        if cancel.is_cancelled() {
                            emit(AgentUiEvent::Cancelled);
                            bail!("turn cancelled during auto-compaction");
                        }
                        emit(AgentUiEvent::CapabilityNotice(format!(
                            "Auto-compaction skipped due to error: {err:#}"
                        )));
                    }
                }
            }
        }

        if config.tools_enabled && !tools_enabled {
            emit(AgentUiEvent::CapabilityNotice(format!(
                "Model '{}' does not advertise 'tools' capability; tools disabled for this turn.",
                config.model
            )));
        }

        let scrubbed_user_text = redaction::scrub_with_secrets(&config.user_text, &secret_refs);
        let resumed_from_existing = config.resume_from_history
            && history.iter().any(|m| {
                m.seq > compacted_until_seq && matches!(m.role, MessageRole::User | MessageRole::Tool)
            });

        // Persist scrubbed user message to SQLite unless resuming an interrupted turn.
        let user_msg_id = if resumed_from_existing {
            history
                .iter()
                .rev()
                .find(|m| m.role == MessageRole::User)
                .or_else(|| history.last())
                .map(|m| m.id.clone())
                .unwrap_or_default()
        } else {
            self.db
                .append_message_async(
                    NewMessage {
                        thread_id: config.thread_id.clone(),
                        role: MessageRole::User,
                        content: scrubbed_user_text.clone(),
                        thinking: None,
                        tool_calls_json: None,
                        tool_name: None,
                        tool_call_id: None,
                        token_estimate: i64::from(estimate_text_tokens(&scrubbed_user_text)),
                    },
                    dynamic_secrets.clone(),
                )
                .await?
                .id
        };

        // Build outgoing conversation messages: [system (+ compacted memory)] + [uncompacted history] (+ [current user]).
        let mut system_prompt = composed.system_prompt.clone();
        if let Some(summary) = thread_state
            .as_ref()
            .and_then(|t| t.compacted_summary.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            system_prompt.push_str(&format!(
                "\n\n[Compacted Conversation Memory (turns up to seq {compacted_until_seq})]\n{summary}"
            ));
        }

        let uncompacted_history: Vec<&Message> = history
            .iter()
            .filter(|m| m.seq > compacted_until_seq)
            .collect();
        let mut conversation_messages: Vec<OllamaChatMessage> =
            Vec::with_capacity(uncompacted_history.len() + 2);
        conversation_messages.push(OllamaChatMessage {
            role: "system".to_string(),
            content: system_prompt,
            ..Default::default()
        });

        for hist_msg in uncompacted_history {
            let images = if hist_msg.role == MessageRole::User {
                self.load_message_images_base64(&hist_msg.id).await
            } else {
                Vec::new()
            };
            conversation_messages.push(stored_message_to_ollama(hist_msg, images));
        }

        let prior_tool_steps = if resumed_from_existing {
            ensure_trailing_tool_call_pairs(&mut conversation_messages);
            if let Some(last_msg) = conversation_messages.last_mut().filter(|m| m.role == "user") {
                if !composed.attached_knowledge_text.is_empty()
                    && !last_msg.content.contains("[Attached Knowledge Context]")
                {
                    last_msg.content = format_user_message_with_knowledge(
                        &last_msg.content,
                        &composed.attached_knowledge_text,
                    );
                }
            }
            conversation_messages
                .iter()
                .rev()
                .take_while(|m| m.role != "user")
                .filter(|m| m.role == "tool")
                .count()
        } else {
            let outgoing_user_content = format_user_message_with_knowledge(
                &scrubbed_user_text,
                &composed.attached_knowledge_text,
            );
            conversation_messages.push(OllamaChatMessage {
                role: "user".to_string(),
                content: outgoing_user_content,
                images: config.user_images.clone(),
                ..Default::default()
            });
            0
        };

        let mut safety = SafetyEngine::new(config.safety_policy.clone());
        let exec_ctx = ToolExecutionContext {
            cwd: config.cwd.clone(),
            active_profile_id: config.profile.id.clone(),
            dynamic_secrets: dynamic_secrets.clone(),
        };

        let max_depth = config.max_turn_depth.max(1);
        let mut final_assistant_message_id = None;
        let mut total_steps = prior_tool_steps;
        let mut consecutive_failures = 0usize;
        let mut plan_steps: Vec<GoalStep> = Vec::new();
        let mut pending_decision_hint: Option<String> = None;

        for iteration in 1..=max_depth {
            if cancel.is_cancelled() {
                emit(AgentUiEvent::Cancelled);
                return Ok(AgentTurnOutcome {
                    user_message_id: user_msg_id.clone(),
                    final_assistant_message_id,
                    iterations: iteration - 1,
                    cancelled: true,
                    circuit_breaker_tripped: None,
                });
            }

            let active_jobs_count = self
                .dispatcher
                .jobs()
                .list(20)
                .into_iter()
                .filter(|j| j.status == JobStatus::Running)
                .count();
            let should_emit_goal_progress = iteration > 1
                || total_steps > 0
                || !plan_steps.is_empty()
                || consecutive_failures > 0
                || active_jobs_count > 0
                || pending_decision_hint.is_some();
            if should_emit_goal_progress {
                emit(AgentUiEvent::GoalProgressUpdated(GoalProgress {
                    iteration,
                    max_iterations: max_depth,
                    total_steps,
                    consecutive_failures,
                    active_jobs: active_jobs_count,
                    plan_steps: plan_steps.clone(),
                    decision_hint: pending_decision_hint.clone(),
                }));
            }

            // Scrub all outgoing messages BEFORE capability prep & network egress.
            scrub_outgoing_messages(&mut conversation_messages, &secret_refs);

            let mut outgoing_for_req = conversation_messages.clone();
            let hint_note = pending_decision_hint.take();
            coalesce_system_messages_to_front(&mut outgoing_for_req, hint_note.as_deref());

            let outgoing_tools = if config.tools_enabled {
                ToolRegistry::tool_definitions()
            } else {
                Vec::new()
            };
            let mut req = ChatRequest::from_settings(
                config.model.clone(),
                outgoing_for_req,
                outgoing_tools,
                &config.settings,
            );
            let adj = req.prepare_for_capabilities(config.show.as_ref());
            if adj.images_stripped_messages > 0 {
                emit(AgentUiEvent::CapabilityNotice(format!(
                    "Stripped historical images from {} message(s) because '{}' lacks 'vision' capability.",
                    adj.images_stripped_messages, config.model
                )));
            }
            if req.options.num_predict.is_none() {
                // Override small model Modelfile defaults (e.g. 512/1024/2048) so thinking + long replies are not cut short.
                req.options.num_predict = Some(-1);
            }

            const MAX_TOOL_CALL_JSON_RETRIES: usize = 2;
            let mut attempt = 0usize;
            let completion = loop {
                let mut attempt_req = req.clone();
                if attempt > 0 {
                    coalesce_system_messages_to_front(
                        &mut attempt_req.messages,
                        Some("[Tool-Call JSON Recovery: Your previous response produced incomplete/invalid JSON tool-call arguments ('unexpected end of JSON input'). Emit ONE valid, complete, concise flat JSON tool call with short single-line arguments (use write_file for multi-line scripts), or answer directly.]"),
                    );
                    if attempt >= 2 {
                        // On final fallback retry, disable thinking and uncap num_predict so reasoning cannot truncate tool JSON.
                        attempt_req.think = match config.show.as_ref() {
                            Some(show) => show.resolve_think(Some(&ThinkValue::Bool(false))),
                            None => Some(ThinkValue::Bool(false)),
                        };
                        attempt_req.options.num_predict = Some(-1);
                    } else {
                        match attempt_req.options.num_predict {
                            None | Some(-1) => attempt_req.options.num_predict = Some(4096),
                            Some(n) if n > 0 && n < 4096 => {
                                attempt_req.options.num_predict = Some(4096);
                            }
                            _ => {}
                        }
                    }
                }

                let stream_res = self
                    .client
                    .chat_stream(attempt_req, cancel.clone(), |chunk| {
                        if let Some(msg) = &chunk.message {
                            if let Some(thinking) = &msg.thinking {
                                if !thinking.is_empty() {
                                    let _ = event_tx
                                        .send(AgentUiEvent::ThinkingDelta(thinking.clone()));
                                    repaint();
                                }
                            }
                            if !msg.content.is_empty() {
                                let _ = event_tx
                                    .send(AgentUiEvent::ContentDelta(msg.content.clone()));
                                repaint();
                            }
                        }
                    })
                    .await;

                match stream_res {
                    Ok(c) => break c,
                    Err(OllamaError::Cancelled) => {
                        emit(AgentUiEvent::Cancelled);
                        return Ok(AgentTurnOutcome {
                            user_message_id: user_msg_id.clone(),
                            final_assistant_message_id,
                            iterations: iteration,
                            cancelled: true,
                            circuit_breaker_tripped: None,
                        });
                    }
                    Err(err)
                        if attempt < MAX_TOOL_CALL_JSON_RETRIES
                            && is_retryable_tool_call_parse_error(&err) =>
                    {
                        attempt += 1;
                        emit(AgentUiEvent::StreamRetryReset {
                            notice: format!(
                                "Ollama returned invalid/truncated tool-call JSON (retrying attempt {}/{})...",
                                attempt + 1,
                                MAX_TOOL_CALL_JSON_RETRIES + 1
                            ),
                        });
                        tokio::select! {
                            _ = cancel.cancelled() => {
                                emit(AgentUiEvent::Cancelled);
                                return Ok(AgentTurnOutcome {
                                    user_message_id: user_msg_id.clone(),
                                    final_assistant_message_id,
                                    iterations: iteration,
                                    cancelled: true,
                                    circuit_breaker_tripped: None,
                                });
                            }
                            _ = tokio::time::sleep(std::time::Duration::from_millis(250)) => {}
                        }
                    }
                    Err(err) => {
                        let scrubbed_err = self.client.scrub(&err.to_string());
                        emit(AgentUiEvent::Error(scrubbed_err.clone()));
                        return Err(anyhow::anyhow!("{scrubbed_err}"));
                    }
                }
            };

            let assistant_tool_calls = completion.message.tool_calls.clone();
            let mut full_content = completion.message.content.clone();
            let mut full_thinking = completion.message.thinking.clone();
            let mut last_done_reason = completion.done_reason.clone();

            if assistant_tool_calls.is_empty() && last_done_reason.as_deref() == Some("length") {
                const MAX_LENGTH_CONTINUATIONS: usize = 3;
                for cont_idx in 0..MAX_LENGTH_CONTINUATIONS {
                    if cancel.is_cancelled() {
                        emit(AgentUiEvent::Cancelled);
                        return Ok(AgentTurnOutcome {
                            user_message_id: user_msg_id.clone(),
                            final_assistant_message_id,
                            iterations: iteration,
                            cancelled: true,
                            circuit_breaker_tripped: None,
                        });
                    }
                    emit(AgentUiEvent::CapabilityNotice(format!(
                        "Model hit output length limit (done_reason=length); auto-continuing ({}/{})...",
                        cont_idx + 1,
                        MAX_LENGTH_CONTINUATIONS
                    )));

                    let mut cont_messages = req.messages.clone();
                    cont_messages.push(OllamaChatMessage {
                        role: "assistant".to_string(),
                        content: redaction::scrub_with_secrets(&full_content, &secret_refs),
                        ..Default::default()
                    });
                    cont_messages.push(OllamaChatMessage {
                        role: "user".to_string(),
                        content: "Continue directly from exact stopping point without repeating earlier text.".to_string(),
                        ..Default::default()
                    });
                    coalesce_system_messages_to_front(&mut cont_messages, None);

                    let mut cont_req = ChatRequest::from_settings(
                        config.model.clone(),
                        cont_messages,
                        Vec::new(),
                        &config.settings,
                    );
                    cont_req.prepare_for_capabilities(config.show.as_ref());
                    cont_req.options.num_predict = Some(-1);

                    let cont_res = self
                        .client
                        .chat_stream(cont_req, cancel.clone(), |chunk| {
                            if let Some(msg) = &chunk.message {
                                if let Some(thinking) = &msg.thinking {
                                    if !thinking.is_empty() {
                                        let _ = event_tx
                                            .send(AgentUiEvent::ThinkingDelta(thinking.clone()));
                                        repaint();
                                    }
                                }
                                if !msg.content.is_empty() {
                                    let _ = event_tx
                                        .send(AgentUiEvent::ContentDelta(msg.content.clone()));
                                    repaint();
                                }
                            }
                        })
                        .await;

                    match cont_res {
                        Ok(cont) => {
                            if let Some(th) = cont.message.thinking.as_deref().filter(|s| !s.is_empty()) {
                                full_thinking.get_or_insert_with(String::new).push_str(th);
                            }
                            if cont.message.content.is_empty() {
                                last_done_reason = cont.done_reason;
                                break;
                            }
                            full_content.push_str(&cont.message.content);
                            last_done_reason = cont.done_reason;
                            if last_done_reason.as_deref() != Some("length") {
                                break;
                            }
                        }
                        Err(OllamaError::Cancelled) => {
                            emit(AgentUiEvent::Cancelled);
                            return Ok(AgentTurnOutcome {
                                user_message_id: user_msg_id.clone(),
                                final_assistant_message_id,
                                iterations: iteration,
                                cancelled: true,
                                circuit_breaker_tripped: None,
                            });
                        }
                        Err(err) => {
                            emit(AgentUiEvent::CapabilityNotice(format!(
                                "Auto-continuation stopped early: {}",
                                self.client.scrub(&err.to_string())
                            )));
                            break;
                        }
                    }
                }

                if last_done_reason.as_deref() == Some("length") {
                    emit(AgentUiEvent::CapabilityNotice(
                        "Response still reached Ollama length limit (done_reason=length). Type 'continue' or check Settings -> num_predict / GPU VRAM.".to_string(),
                    ));
                }
            }

            let parsed_plan = extract_plan_steps(&full_content);
            if !parsed_plan.is_empty() {
                plan_steps = parsed_plan;
            }
            let tool_calls_json = if assistant_tool_calls.is_empty() {
                None
            } else {
                Some(
                    serde_json::to_string(&assistant_tool_calls)
                        .context("failed to serialize assistant tool_calls")?,
                )
            };

            let token_est = i64::from(estimate_text_tokens(&full_content));
            let assistant_msg = self
                .db
                .append_message_async(
                    NewMessage {
                        thread_id: config.thread_id.clone(),
                        role: MessageRole::Assistant,
                        content: full_content.clone(),
                        thinking: full_thinking,
                        tool_calls_json,
                        tool_name: None,
                        tool_call_id: None,
                        token_estimate: token_est,
                    },
                    dynamic_secrets.clone(),
                )
                .await?;
            final_assistant_message_id = Some(assistant_msg.id.clone());

            // Push assistant message (scrubbed, omitting thinking from prompt history to save ctx).
            let mut outgoing_assistant = OllamaChatMessage {
                role: "assistant".to_string(),
                content: redaction::scrub_with_secrets(&full_content, &secret_refs),
                thinking: None,
                images: Vec::new(),
                tool_calls: assistant_tool_calls.clone(),
                tool_name: None,
                tool_call_id: None,
            };
            scrub_tool_calls_in_place(&mut outgoing_assistant.tool_calls, &secret_refs);
            conversation_messages.push(outgoing_assistant);

            if assistant_tool_calls.is_empty() {
                emit(AgentUiEvent::TurnComplete {
                    assistant_message_id: final_assistant_message_id.clone(),
                    total_steps,
                });
                return Ok(AgentTurnOutcome {
                    user_message_id: user_msg_id.clone(),
                    final_assistant_message_id,
                    iterations: iteration,
                    cancelled: false,
                    circuit_breaker_tripped: None,
                });
            }

            // Execute / gate each tool call, guaranteeing a paired `tool` message for EVERY call.
            let mut iter_timed_out = false;
            let mut iter_last_failed_tool: Option<String> = None;

            for (idx, call) in assistant_tool_calls.iter().enumerate() {
                total_steps += 1;
                let raw_tool_name = call.function.name.clone();
                emit(AgentUiEvent::ToolCallStarted {
                    call_id: call.id.clone(),
                    tool_name: raw_tool_name.clone(),
                    arguments: call.function.arguments.clone(),
                });

                let parsed = match self.dispatcher.parse_tool_call(call) {
                    Ok(p) => p,
                    Err(parse_err) => {
                        consecutive_failures += 1;
                        iter_last_failed_tool = Some(raw_tool_name.clone());
                        let msg = format!("Tool argument error: {parse_err}");
                        self.record_paired_tool_message(
                            &config.thread_id,
                            &raw_tool_name,
                            call.id.clone(),
                            &msg,
                            &dynamic_secrets,
                            &mut conversation_messages,
                        )
                        .await?;
                        emit(AgentUiEvent::ToolCallCompleted {
                            call_id: call.id.clone(),
                            tool_name: raw_tool_name,
                            success: false,
                            output: msg,
                            decision: None,
                        });
                        continue;
                    }
                };

                let action = parsed.to_safety_action(&config.cwd);
                let decision = safety.evaluate(config.profile.safety_mode, &action);

                match decision {
                    SafetyDecision::BlockCatastrophic { reason } => {
                        let refusal = format!("Blocked by catastrophic safety gate: {reason}");
                        let tool_msg = self
                            .record_paired_tool_message(
                                &config.thread_id,
                                parsed.tool_name(),
                                call.id.clone(),
                                &refusal,
                                &dynamic_secrets,
                                &mut conversation_messages,
                            )
                            .await?;
                        self.maybe_log_tool_audit(
                            &config,
                            Some(&tool_msg.id),
                            &parsed,
                            CommandChannel::AiRunner,
                            CommandDecision::BlockedCatastrophic,
                            None,
                            false,
                            0,
                            "",
                            &reason,
                            &dynamic_secrets,
                        )
                        .await?;

                        emit(AgentUiEvent::Blocked {
                            tool_name: parsed.tool_name().to_string(),
                            reason: reason.clone(),
                        });
                        emit(AgentUiEvent::ToolCallCompleted {
                            call_id: call.id.clone(),
                            tool_name: parsed.tool_name().to_string(),
                            success: false,
                            output: refusal,
                            decision: Some(CommandDecision::BlockedCatastrophic),
                        });
                    }

                    SafetyDecision::BreakCircuit { reason } => {
                        let breaker_msg =
                            format!("Execution paused by safety circuit breaker: {reason}");
                        self.record_paired_tool_message(
                            &config.thread_id,
                            parsed.tool_name(),
                            call.id.clone(),
                            &breaker_msg,
                            &dynamic_secrets,
                            &mut conversation_messages,
                        )
                        .await?;
                        emit(AgentUiEvent::ToolCallCompleted {
                            call_id: call.id.clone(),
                            tool_name: parsed.tool_name().to_string(),
                            success: false,
                            output: breaker_msg.clone(),
                            decision: None,
                        });

                        // Pair every remaining unexecuted tool call in this assistant turn.
                        for rem in &assistant_tool_calls[idx + 1..] {
                            let rem_msg = format!(
                                "Skipped because safety circuit breaker paused execution: {reason}"
                            );
                            self.record_paired_tool_message(
                                &config.thread_id,
                                &rem.function.name,
                                rem.id.clone(),
                                &rem_msg,
                                &dynamic_secrets,
                                &mut conversation_messages,
                            )
                            .await?;
                        }

                        emit(AgentUiEvent::CircuitBreakerTripped {
                            reason: reason.clone(),
                        });
                        emit(AgentUiEvent::TurnComplete {
                            assistant_message_id: final_assistant_message_id.clone(),
                            total_steps,
                        });
                        return Ok(AgentTurnOutcome {
                            user_message_id: user_msg_id.clone(),
                            final_assistant_message_id,
                            iterations: iteration,
                            cancelled: false,
                            circuit_breaker_tripped: Some(reason),
                        });
                    }

                    SafetyDecision::AutoApprove => {
                        let res = self
                            .dispatcher
                            .execute(&parsed, &exec_ctx, cancel.clone())
                            .await;
                        if res.cancelled || cancel.is_cancelled() {
                            self.cancel_remaining_tool_calls(
                                &config.thread_id,
                                &assistant_tool_calls[idx..],
                                &dynamic_secrets,
                                &mut conversation_messages,
                            )
                            .await?;
                            emit(AgentUiEvent::Cancelled);
                            return Ok(AgentTurnOutcome {
                                user_message_id: user_msg_id.clone(),
                                final_assistant_message_id,
                                iterations: iteration,
                                cancelled: true,
                                circuit_breaker_tripped: None,
                            });
                        }

                        let tool_msg = self
                            .record_paired_tool_message(
                                &config.thread_id,
                                parsed.tool_name(),
                                call.id.clone(),
                                &res.output,
                                &dynamic_secrets,
                                &mut conversation_messages,
                            )
                            .await?;
                        self.log_executed_tool(
                            &config,
                            &tool_msg.id,
                            &parsed,
                            &res,
                            CommandDecision::AutoApproved,
                            &dynamic_secrets,
                        )
                        .await?;
                        record_goal_tool_outcome(
                            &parsed,
                            &res,
                            self.dispatcher.jobs(),
                            &emit,
                            &mut consecutive_failures,
                            &mut iter_timed_out,
                            &mut iter_last_failed_tool,
                        );
                        emit(AgentUiEvent::ToolCallCompleted {
                            call_id: call.id.clone(),
                            tool_name: parsed.tool_name().to_string(),
                            success: res.success,
                            output: res.output,
                            decision: Some(CommandDecision::AutoApproved),
                        });
                    }

                    SafetyDecision::NeedsApproval {
                        reason,
                        risk,
                        editable_command,
                    } => {
                        if cancel.is_cancelled() {
                            self.cancel_remaining_tool_calls(
                                &config.thread_id,
                                &assistant_tool_calls[idx..],
                                &dynamic_secrets,
                                &mut conversation_messages,
                            )
                            .await?;
                            emit(AgentUiEvent::Cancelled);
                            return Ok(AgentTurnOutcome {
                                user_message_id: user_msg_id.clone(),
                                final_assistant_message_id,
                                iterations: iteration,
                                cancelled: true,
                                circuit_breaker_tripped: None,
                            });
                        }

                        let diff_preview = parsed.write_diff_preview(&config.cwd).map(|d| {
                            redaction::scrub_with_secrets(&d.preview, &secret_refs)
                        });
                        let (resp_tx, resp_rx) = oneshot::channel();
                        emit(AgentUiEvent::ApprovalRequired(ApprovalRequest {
                            call_id: call.id.clone(),
                            tool_name: parsed.tool_name().to_string(),
                            arguments: call.function.arguments.clone(),
                            reason: redaction::scrub_with_secrets(&reason, &secret_refs),
                            risk,
                            editable_command: editable_command.map(|c| {
                                redaction::scrub_with_secrets(&c, &secret_refs)
                            }),
                            diff_preview,
                            responder: resp_tx,
                        }));

                        let approval_result = tokio::select! {
                            biased;
                            _ = cancel.cancelled() => None,
                            res = resp_rx => Some(res),
                        };

                        let Some(rx_res) = approval_result else {
                            self.cancel_remaining_tool_calls(
                                &config.thread_id,
                                &assistant_tool_calls[idx..],
                                &dynamic_secrets,
                                &mut conversation_messages,
                            )
                            .await?;
                            emit(AgentUiEvent::Cancelled);
                            return Ok(AgentTurnOutcome {
                                user_message_id: user_msg_id.clone(),
                                final_assistant_message_id,
                                iterations: iteration,
                                cancelled: true,
                                circuit_breaker_tripped: None,
                            });
                        };

                        let response = match rx_res {
                            Ok(r) => r,
                            Err(_) => {
                                if cancel.is_cancelled() {
                                    self.cancel_remaining_tool_calls(
                                        &config.thread_id,
                                        &assistant_tool_calls[idx..],
                                        &dynamic_secrets,
                                        &mut conversation_messages,
                                    )
                                    .await?;
                                    emit(AgentUiEvent::Cancelled);
                                    return Ok(AgentTurnOutcome {
                                        user_message_id: user_msg_id.clone(),
                                        final_assistant_message_id,
                                        iterations: iteration,
                                        cancelled: true,
                                        circuit_breaker_tripped: None,
                                    });
                                }
                                ApprovalResponse::Reject("Approval prompt closed".to_string())
                            }
                        };

                        match response {
                            ApprovalResponse::Reject(reject_reason) => {
                                let clean_reason =
                                    redaction::scrub_with_secrets(&reject_reason, &secret_refs);
                                let refusal = if clean_reason.trim().is_empty() {
                                    "Rejected by user.".to_string()
                                } else {
                                    format!("Rejected by user: {clean_reason}")
                                };
                                let tool_msg = self
                                    .record_paired_tool_message(
                                        &config.thread_id,
                                        parsed.tool_name(),
                                        call.id.clone(),
                                        &refusal,
                                        &dynamic_secrets,
                                        &mut conversation_messages,
                                    )
                                    .await?;
                                self.maybe_log_tool_audit(
                                    &config,
                                    Some(&tool_msg.id),
                                    &parsed,
                                    CommandChannel::AiRunner,
                                    CommandDecision::Rejected,
                                    None,
                                    false,
                                    0,
                                    "",
                                    &clean_reason,
                                    &dynamic_secrets,
                                )
                                .await?;
                                emit(AgentUiEvent::ToolCallCompleted {
                                    call_id: call.id.clone(),
                                    tool_name: parsed.tool_name().to_string(),
                                    success: false,
                                    output: refusal,
                                    decision: Some(CommandDecision::Rejected),
                                });
                            }

                            ApprovalResponse::SendToInteractivePty(cmd) => {
                                let target_cmd = if cmd.trim().is_empty() {
                                    match &parsed {
                                        ParsedToolCall::RunCommand(a) => a.command.clone(),
                                        _ => String::new(),
                                    }
                                } else {
                                    cmd
                                };

                                // Non-bypassable catastrophic check on edited PTY command.
                                let class = classify_command(&target_cmd, &config.cwd);
                                if let Some(cat) = class.catastrophic {
                                    let refusal = format!(
                                        "Blocked by catastrophic safety gate: {}",
                                        cat.reason
                                    );
                                    let tool_msg = self
                                        .record_paired_tool_message(
                                            &config.thread_id,
                                            parsed.tool_name(),
                                            call.id.clone(),
                                            &refusal,
                                            &dynamic_secrets,
                                            &mut conversation_messages,
                                        )
                                        .await?;
                                    self.db
                                        .append_command_log_async(
                                            NewCommandLog {
                                                thread_id: Some(config.thread_id.clone()),
                                                message_id: Some(tool_msg.id),
                                                channel: CommandChannel::InteractivePtyBridge,
                                                safety_mode: config.profile.safety_mode,
                                                decision: CommandDecision::BlockedCatastrophic,
                                                command: target_cmd,
                                                cwd: config.cwd.to_string_lossy().into_owned(),
                                                exit_code: None,
                                                timed_out: false,
                                                duration_ms: 0,
                                                stdout_excerpt: String::new(),
                                                stderr_excerpt: cat.reason.clone(),
                                            },
                                            dynamic_secrets.clone(),
                                        )
                                        .await?;
                                    emit(AgentUiEvent::Blocked {
                                        tool_name: parsed.tool_name().to_string(),
                                        reason: cat.reason,
                                    });
                                    emit(AgentUiEvent::ToolCallCompleted {
                                        call_id: call.id.clone(),
                                        tool_name: parsed.tool_name().to_string(),
                                        success: false,
                                        output: refusal,
                                        decision: Some(CommandDecision::BlockedCatastrophic),
                                    });
                                    continue;
                                }

                                let was_edited = match &parsed {
                                    ParsedToolCall::RunCommand(a) => a.command != target_cmd,
                                    _ => false,
                                };
                                let pty_decision = if was_edited {
                                    CommandDecision::UserEditedApproved
                                } else {
                                    CommandDecision::UserApproved
                                };

                                let (bridge_ok, bridge_msg) = match &config.pty_bridge {
                                    Some(cb) => match cb(&target_cmd) {
                                        Ok(()) => (
                                            true,
                                            "Sent to interactive terminal; awaiting user observation."
                                                .to_string(),
                                        ),
                                        Err(err) => (
                                            false,
                                            format!(
                                                "Failed to send command to interactive terminal: {err:#}"
                                            ),
                                        ),
                                    },
                                    None => (
                                        false,
                                        "Interactive terminal bridge is not attached; command was not dispatched."
                                            .to_string(),
                                    ),
                                };

                                let tool_msg = self
                                    .record_paired_tool_message(
                                        &config.thread_id,
                                        parsed.tool_name(),
                                        call.id.clone(),
                                        &bridge_msg,
                                        &dynamic_secrets,
                                        &mut conversation_messages,
                                    )
                                    .await?;
                                self.db
                                    .append_command_log_async(
                                        NewCommandLog {
                                            thread_id: Some(config.thread_id.clone()),
                                            message_id: Some(tool_msg.id),
                                            channel: CommandChannel::InteractivePtyBridge,
                                            safety_mode: config.profile.safety_mode,
                                            decision: pty_decision,
                                            command: target_cmd,
                                            cwd: config.cwd.to_string_lossy().into_owned(),
                                            exit_code: None,
                                            timed_out: false,
                                            duration_ms: 0,
                                            stdout_excerpt: String::new(),
                                            stderr_excerpt: if bridge_ok {
                                                String::new()
                                            } else {
                                                bridge_msg.clone()
                                            },
                                        },
                                        dynamic_secrets.clone(),
                                    )
                                    .await?;
                                emit(AgentUiEvent::ToolCallCompleted {
                                    call_id: call.id.clone(),
                                    tool_name: parsed.tool_name().to_string(),
                                    success: bridge_ok,
                                    output: bridge_msg,
                                    decision: Some(pty_decision),
                                });
                            }

                            ApprovalResponse::Approve => {
                                let res = self
                                    .dispatcher
                                    .execute(&parsed, &exec_ctx, cancel.clone())
                                    .await;
                                if res.cancelled || cancel.is_cancelled() {
                                    self.cancel_remaining_tool_calls(
                                        &config.thread_id,
                                        &assistant_tool_calls[idx..],
                                        &dynamic_secrets,
                                        &mut conversation_messages,
                                    )
                                    .await?;
                                    emit(AgentUiEvent::Cancelled);
                                    return Ok(AgentTurnOutcome {
                                        user_message_id: user_msg_id.clone(),
                                        final_assistant_message_id,
                                        iterations: iteration,
                                        cancelled: true,
                                        circuit_breaker_tripped: None,
                                    });
                                }

                                let tool_msg = self
                                    .record_paired_tool_message(
                                        &config.thread_id,
                                        parsed.tool_name(),
                                        call.id.clone(),
                                        &res.output,
                                        &dynamic_secrets,
                                        &mut conversation_messages,
                                    )
                                    .await?;
                                self.log_executed_tool(
                                    &config,
                                    &tool_msg.id,
                                    &parsed,
                                    &res,
                                    CommandDecision::UserApproved,
                                    &dynamic_secrets,
                                )
                                .await?;
                                record_goal_tool_outcome(
                                    &parsed,
                                    &res,
                                    self.dispatcher.jobs(),
                                    &emit,
                                    &mut consecutive_failures,
                                    &mut iter_timed_out,
                                    &mut iter_last_failed_tool,
                                );
                                emit(AgentUiEvent::ToolCallCompleted {
                                    call_id: call.id.clone(),
                                    tool_name: parsed.tool_name().to_string(),
                                    success: res.success,
                                    output: res.output,
                                    decision: Some(CommandDecision::UserApproved),
                                });
                            }

                            ApprovalResponse::ApproveEdited(edited_cmd) => {
                                let (effective_parsed, audit_decision) = match parsed.clone() {
                                    ParsedToolCall::RunCommand(mut args) => {
                                        args.command = edited_cmd;
                                        // Re-check catastrophic gate on user-edited command!
                                        let check_cwd = crate::tools::command_tool::resolve_command_cwd(
                                            args.cwd.as_deref(),
                                            &config.cwd,
                                        );
                                        let class = classify_command(&args.command, &check_cwd);
                                        if let Some(cat) = class.catastrophic {
                                            let refusal = format!(
                                                "Blocked by catastrophic safety gate: {}",
                                                cat.reason
                                            );
                                            let edited_parsed = ParsedToolCall::RunCommand(args);
                                            let tool_msg = self
                                                .record_paired_tool_message(
                                                    &config.thread_id,
                                                    edited_parsed.tool_name(),
                                                    call.id.clone(),
                                                    &refusal,
                                                    &dynamic_secrets,
                                                    &mut conversation_messages,
                                                )
                                                .await?;
                                            self.maybe_log_tool_audit(
                                                &config,
                                                Some(&tool_msg.id),
                                                &edited_parsed,
                                                CommandChannel::AiRunner,
                                                CommandDecision::BlockedCatastrophic,
                                                None,
                                                false,
                                                0,
                                                "",
                                                &cat.reason,
                                                &dynamic_secrets,
                                            )
                                            .await?;
                                            emit(AgentUiEvent::Blocked {
                                                tool_name: edited_parsed.tool_name().to_string(),
                                                reason: cat.reason,
                                            });
                                            emit(AgentUiEvent::ToolCallCompleted {
                                                call_id: call.id.clone(),
                                                tool_name: edited_parsed.tool_name().to_string(),
                                                success: false,
                                                output: refusal,
                                                decision: Some(CommandDecision::BlockedCatastrophic),
                                            });
                                            continue;
                                        }
                                        (
                                            ParsedToolCall::RunCommand(args),
                                            CommandDecision::UserEditedApproved,
                                        )
                                    }
                                    other => (other, CommandDecision::UserApproved),
                                };

                                let res = self
                                    .dispatcher
                                    .execute(&effective_parsed, &exec_ctx, cancel.clone())
                                    .await;
                                if res.cancelled || cancel.is_cancelled() {
                                    self.cancel_remaining_tool_calls(
                                        &config.thread_id,
                                        &assistant_tool_calls[idx..],
                                        &dynamic_secrets,
                                        &mut conversation_messages,
                                    )
                                    .await?;
                                    emit(AgentUiEvent::Cancelled);
                                    return Ok(AgentTurnOutcome {
                                        user_message_id: user_msg_id.clone(),
                                        final_assistant_message_id,
                                        iterations: iteration,
                                        cancelled: true,
                                        circuit_breaker_tripped: None,
                                    });
                                }

                                record_goal_tool_outcome(
                                    &effective_parsed,
                                    &res,
                                    self.dispatcher.jobs(),
                                    &emit,
                                    &mut consecutive_failures,
                                    &mut iter_timed_out,
                                    &mut iter_last_failed_tool,
                                );

                                let tool_msg = self
                                    .record_paired_tool_message(
                                        &config.thread_id,
                                        effective_parsed.tool_name(),
                                        call.id.clone(),
                                        &res.output,
                                        &dynamic_secrets,
                                        &mut conversation_messages,
                                    )
                                    .await?;
                                self.log_executed_tool(
                                    &config,
                                    &tool_msg.id,
                                    &effective_parsed,
                                    &res,
                                    audit_decision,
                                    &dynamic_secrets,
                                )
                                .await?;
                                emit(AgentUiEvent::ToolCallCompleted {
                                    call_id: call.id.clone(),
                                    tool_name: effective_parsed.tool_name().to_string(),
                                    success: res.success,
                                    output: res.output,
                                    decision: Some(audit_decision),
                                });
                            }
                        }
                    }
                }
            }

            pending_decision_hint = build_decision_hint(
                iter_timed_out,
                consecutive_failures,
                iter_last_failed_tool.as_deref(),
            );
        }

        let reason = format!(
            "Agent reached maximum turn depth ({max_depth}) without a final response"
        );
        emit(AgentUiEvent::CircuitBreakerTripped {
            reason: reason.clone(),
        });
        emit(AgentUiEvent::TurnComplete {
            assistant_message_id: final_assistant_message_id.clone(),
            total_steps,
        });
        Ok(AgentTurnOutcome {
            user_message_id: user_msg_id.clone(),
            final_assistant_message_id,
            iterations: max_depth,
            cancelled: false,
            circuit_breaker_tripped: Some(reason),
        })
    }

    async fn record_paired_tool_message(
        &self,
        thread_id: &str,
        tool_name: &str,
        tool_call_id: Option<String>,
        raw_content: &str,
        dynamic_secrets: &[String],
        conversation_messages: &mut Vec<OllamaChatMessage>,
    ) -> anyhow::Result<Message> {
        let secret_refs: Vec<&str> = dynamic_secrets.iter().map(String::as_str).collect();
        let scrubbed = redaction::scrub_with_secrets(raw_content, &secret_refs);
        let msg = self
            .db
            .append_message_async(
                NewMessage {
                    thread_id: thread_id.to_string(),
                    role: MessageRole::Tool,
                    content: scrubbed.clone(),
                    thinking: None,
                    tool_calls_json: None,
                    tool_name: Some(tool_name.to_string()),
                    tool_call_id: tool_call_id.clone(),
                    token_estimate: i64::from(estimate_text_tokens(&scrubbed)),
                },
                dynamic_secrets.to_vec(),
            )
            .await?;

        conversation_messages.push(OllamaChatMessage {
            role: "tool".to_string(),
            content: scrubbed,
            thinking: None,
            images: Vec::new(),
            tool_calls: Vec::new(),
            tool_name: Some(tool_name.to_string()),
            tool_call_id,
        });

        Ok(msg)
    }

    async fn cancel_remaining_tool_calls(
        &self,
        thread_id: &str,
        remaining_calls: &[OllamaToolCall],
        dynamic_secrets: &[String],
        conversation_messages: &mut Vec<OllamaChatMessage>,
    ) -> anyhow::Result<()> {
        for call in remaining_calls {
            self.record_paired_tool_message(
                thread_id,
                &call.function.name,
                call.id.clone(),
                "Cancelled by user.",
                dynamic_secrets,
                conversation_messages,
            )
            .await?;
        }
        Ok(())
    }

    async fn log_executed_tool(
        &self,
        config: &AgentTurnConfig,
        message_id: &str,
        parsed: &ParsedToolCall,
        res: &crate::tools::ToolExecutionResult,
        decision: CommandDecision,
        dynamic_secrets: &[String],
    ) -> anyhow::Result<()> {
        match (&parsed, &res.command_output) {
            (ParsedToolCall::RunCommand(_), Some(cmd_out)) => {
                self.maybe_log_tool_audit(
                    config,
                    Some(message_id),
                    parsed,
                    CommandChannel::AiRunner,
                    decision,
                    cmd_out.exit_code,
                    cmd_out.timed_out,
                    cmd_out.duration_ms as i64,
                    &cmd_out.stdout,
                    &cmd_out.stderr,
                    dynamic_secrets,
                )
                .await
            }
            (ParsedToolCall::RunCommand(_), None) => {
                let (stdout, stderr) = if res.success {
                    (res.output.as_str(), "")
                } else {
                    ("", res.output.as_str())
                };
                self.maybe_log_tool_audit(
                    config,
                    Some(message_id),
                    parsed,
                    CommandChannel::AiRunner,
                    decision,
                    None,
                    false,
                    0,
                    stdout,
                    stderr,
                    dynamic_secrets,
                )
                .await
            }
            (ParsedToolCall::WriteFile(_), _) | (ParsedToolCall::EditFile(_), _) => {
                let (exit_code, stdout, stderr) = if res.success {
                    (Some(0), res.output.as_str(), "")
                } else {
                    (Some(1), "", res.output.as_str())
                };
                self.maybe_log_tool_audit(
                    config,
                    Some(message_id),
                    parsed,
                    CommandChannel::AiRunner,
                    decision,
                    exit_code,
                    false,
                    0,
                    stdout,
                    stderr,
                    dynamic_secrets,
                )
                .await
            }
            _ => Ok(()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn maybe_log_tool_audit(
        &self,
        config: &AgentTurnConfig,
        message_id: Option<&str>,
        parsed: &ParsedToolCall,
        channel: CommandChannel,
        decision: CommandDecision,
        exit_code: Option<i32>,
        timed_out: bool,
        duration_ms: i64,
        stdout_excerpt: &str,
        stderr_excerpt: &str,
        dynamic_secrets: &[String],
    ) -> anyhow::Result<()> {
        let (command_str, cwd_str) = match parsed {
            ParsedToolCall::RunCommand(args) => {
                let resolved_cwd =
                    crate::tools::command_tool::resolve_command_cwd(args.cwd.as_deref(), &config.cwd);
                let cmd_label = if args.background {
                    format!("[background] {}", args.command)
                } else {
                    args.command.clone()
                };
                (
                    cmd_label,
                    resolved_cwd.to_string_lossy().into_owned(),
                )
            }
            ParsedToolCall::WriteFile(args) => {
                let target = resolve_tool_path(&args.path, &config.cwd)
                    .unwrap_or_else(|_| PathBuf::from(&args.path));
                let mode = args.mode.as_deref().unwrap_or("overwrite");
                (
                    format!("write_file ({mode}): {}", target.display()),
                    config.cwd.to_string_lossy().into_owned(),
                )
            }
            ParsedToolCall::EditFile(args) => {
                let target = resolve_tool_path(&args.path, &config.cwd)
                    .unwrap_or_else(|_| PathBuf::from(&args.path));
                (
                    format!("edit_file: {}", target.display()),
                    config.cwd.to_string_lossy().into_owned(),
                )
            }
            _ => return Ok(()),
        };

        self.db
            .append_command_log_async(
                NewCommandLog {
                    thread_id: Some(config.thread_id.clone()),
                    message_id: message_id.map(ToString::to_string),
                    channel,
                    safety_mode: config.profile.safety_mode,
                    decision,
                    command: command_str,
                    cwd: cwd_str,
                    exit_code,
                    timed_out,
                    duration_ms,
                    stdout_excerpt: stdout_excerpt.to_string(),
                    stderr_excerpt: stderr_excerpt.to_string(),
                },
                dynamic_secrets.to_vec(),
            )
            .await?;

        Ok(())
    }

    /// Compact older messages in `config.thread_id` into a persistent AI memory summary
    /// stored on the `threads` row, leaving raw `messages` intact in SQLite for UI viewing.
    pub async fn compact_thread(
        &self,
        config: &AgentCompactionConfig,
        cancel: CancellationToken,
    ) -> anyhow::Result<CompactionOutcome> {
        let dynamic_secrets = config.profile.dynamic_secrets();
        let secret_refs: Vec<&str> = dynamic_secrets.iter().map(String::as_str).collect();

        let thread = self
            .db
            .get_thread_async(config.thread_id.clone())
            .await?
            .with_context(|| format!("thread '{}' not found", config.thread_id))?;

        let tid = config.thread_id.clone();
        let all_messages = self
            .db
            .with_conn_async(move |conn| {
                let mut stmt = conn.prepare(
                    "SELECT id, thread_id, seq, role, content, thinking,
                            tool_calls_json, tool_name, tool_call_id, token_estimate, created_at
                     FROM messages
                     WHERE thread_id = ?1
                     ORDER BY seq ASC",
                )?;
                let rows = stmt
                    .query_map(rusqlite::params![tid], |row| {
                        use std::str::FromStr;
                        let role_str: String = row.get(3)?;
                        let role = MessageRole::from_str(&role_str).map_err(|e| {
                            rusqlite::Error::FromSqlConversionFailure(
                                3,
                                rusqlite::types::Type::Text,
                                e.into(),
                            )
                        })?;
                        Ok(Message {
                            id: row.get(0)?,
                            thread_id: row.get(1)?,
                            seq: row.get(2)?,
                            role,
                            content: row.get(4)?,
                            thinking: row.get(5)?,
                            tool_calls_json: row.get(6)?,
                            tool_name: row.get(7)?,
                            tool_call_id: row.get(8)?,
                            token_estimate: row.get(9)?,
                            created_at: row.get(10)?,
                        })
                    })?
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(rows)
            })
            .await?;

        let uncompacted: Vec<Message> = all_messages
            .into_iter()
            .filter(|m| m.seq > thread.compacted_until_seq)
            .collect();
        if uncompacted.is_empty() {
            bail!("No uncompacted messages available to compact.");
        }

        let cutoff_seq = find_safe_compaction_cutoff(&uncompacted, config.keep_recent_user_turns)
            .or_else(|| find_safe_compaction_cutoff(&uncompacted, 0))
            .context("unable to determine a safe compaction boundary without splitting a tool turn")?;

        let to_compact: Vec<&Message> = uncompacted
            .iter()
            .filter(|m| m.seq <= cutoff_seq)
            .collect();
        if to_compact.is_empty() {
            bail!("No messages eligible for compaction before seq {cutoff_seq}.");
        }

        let effective_ctx = clamp_num_ctx(
            config
                .settings
                .options
                .num_ctx
                .unwrap_or(crate::config::DEFAULT_NUM_CTX),
            config.show.as_ref(),
        );
        // Reserve room for compaction instructions + output summary tokens
        let batch_token_budget = ((effective_ctx as u64 * 60) / 100).max(1_500) as usize;

        let formatted_msgs: Vec<(u32, String)> = to_compact
            .iter()
            .map(|m| {
                let block = format_message_for_compaction(m, &secret_refs);
                let tok = estimate_text_tokens(&block).max(1);
                (tok, block)
            })
            .collect();

        // Split into sequential batches if the uncompacted history exceeds batch_token_budget.
        let mut rolling_summary = thread
            .compacted_summary
            .as_deref()
            .map(|s| redaction::scrub_with_secrets(s, &secret_refs))
            .unwrap_or_default();

        let mut idx = 0usize;
        while idx < formatted_msgs.len() {
            if cancel.is_cancelled() {
                bail!("compaction cancelled");
            }
            let summary_tokens = estimate_text_tokens(&rolling_summary) as usize;
            let remaining_budget = batch_token_budget.saturating_sub(summary_tokens).max(800);

            let mut batch_blocks = Vec::new();
            let mut batch_tok = 0usize;
            while idx < formatted_msgs.len() {
                let (tok, ref block) = formatted_msgs[idx];
                if !batch_blocks.is_empty() && batch_tok + (tok as usize) > remaining_budget {
                    break;
                }
                batch_blocks.push(block.as_str());
                batch_tok += tok as usize;
                idx += 1;
            }

            let mut user_prompt = String::new();
            if !rolling_summary.trim().is_empty() {
                user_prompt.push_str("### Existing Memory Summary\n");
                user_prompt.push_str(rolling_summary.trim());
                user_prompt.push_str("\n\n");
            }
            user_prompt.push_str("### Conversation Turns to Compact Into Memory\n");
            user_prompt.push_str(&batch_blocks.join("\n\n"));

            let mut compact_settings = config.settings.clone().normalized();
            compact_settings.stream = true;
            compact_settings.think = Some(ThinkValue::Bool(false));
            compact_settings.options.num_predict = Some(1024);

            let mut req = ChatRequest::from_settings(
                config.model.clone(),
                vec![
                    OllamaChatMessage {
                        role: "system".to_string(),
                        content: COMPACTION_SYSTEM_PROMPT.to_string(),
                        ..Default::default()
                    },
                    OllamaChatMessage {
                        role: "user".to_string(),
                        content: redaction::scrub_with_secrets(&user_prompt, &secret_refs),
                        ..Default::default()
                    },
                ],
                Vec::new(),
                &compact_settings,
            );
            req.prepare_for_capabilities(config.show.as_ref());

            let repaint_cb = config.repaint_cb.clone();
            let completion = self
                .client
                .chat_stream(req, cancel.clone(), move |_| {
                    if let Some(cb) = &repaint_cb {
                        cb();
                    }
                })
                .await
                .map_err(|e| anyhow::anyhow!("{}", self.client.scrub(&e.to_string())))?;

            let next_summary = redaction::scrub_with_secrets(&completion.message.content, &secret_refs)
                .trim()
                .to_string();
            if next_summary.is_empty() {
                bail!("model returned an empty memory summary during compaction");
            }
            rolling_summary = next_summary;
        }

        let summary_tokens = estimate_text_tokens(&rolling_summary);
        let updated_thread = self
            .db
            .update_thread_compaction_async(
                config.thread_id.clone(),
                rolling_summary,
                cutoff_seq,
                i64::from(summary_tokens),
                dynamic_secrets,
            )
            .await?;

        Ok(CompactionOutcome {
            thread: updated_thread,
            compacted_count: to_compact.len(),
            summary_tokens,
        })
    }

    async fn load_message_images_base64(&self, message_id: &str) -> Vec<String> {
        use base64::engine::general_purpose::STANDARD;
        use base64::Engine;

        let msg_id = message_id.to_string();
        let db = self.db.clone();
        tokio::task::spawn_blocking(move || {
            let Ok(attachments) = db.list_attachments_for_message(&msg_id) else {
                return Vec::new();
            };
            let mut encoded = Vec::with_capacity(attachments.len());
            for att in attachments {
                let abs = db.attachment_abs_path(&att.rel_path);
                if let Ok(bytes) = std::fs::read(&abs) {
                    encoded.push(STANDARD.encode(bytes));
                }
            }
            encoded
        })
        .await
        .unwrap_or_default()
    }
}

fn stored_message_to_ollama(msg: &Message, images: Vec<String>) -> OllamaChatMessage {
    let tool_calls = msg
        .tool_calls_json
        .as_deref()
        .and_then(|raw| serde_json::from_str::<Vec<OllamaToolCall>>(raw).ok())
        .unwrap_or_default();

    OllamaChatMessage {
        role: msg.role.as_str().to_string(),
        content: msg.content.clone(),
        thinking: None,
        images,
        tool_calls,
        tool_name: msg.tool_name.clone(),
        tool_call_id: msg.tool_call_id.clone(),
    }
}

fn scrub_outgoing_messages(messages: &mut [OllamaChatMessage], dynamic_secrets: &[&str]) {
    for msg in messages {
        msg.content = redaction::scrub_with_secrets(&msg.content, dynamic_secrets);
        if let Some(thinking) = &msg.thinking {
            msg.thinking = Some(redaction::scrub_with_secrets(thinking, dynamic_secrets));
        }
        scrub_tool_calls_in_place(&mut msg.tool_calls, dynamic_secrets);
    }
}

/// Ensure at most one `role: "system"` message exists and that it is strictly at index `0`.
/// Strict Jinja chat templates (such as Qwen3/3.5/3.8) raise HTTP 500
/// (`System message must be at the beginning.`) if any `system` message appears later.
fn coalesce_system_messages_to_front(
    messages: &mut Vec<OllamaChatMessage>,
    extra_system_note: Option<&str>,
) {
    let mut extra_notes: Vec<String> = Vec::new();
    let mut idx = 0usize;
    let mut kept = Vec::with_capacity(messages.len());

    for msg in messages.drain(..) {
        if msg.role == "system" && idx > 0 {
            let trimmed = msg.content.trim();
            if !trimmed.is_empty() {
                extra_notes.push(trimmed.to_string());
            }
        } else {
            kept.push(msg);
        }
        idx += 1;
    }

    if let Some(note) = extra_system_note.map(str::trim).filter(|s| !s.is_empty()) {
        extra_notes.push(note.to_string());
    }

    if !extra_notes.is_empty() {
        let joined = extra_notes.join("\n\n");
        if let Some(first) = kept.first_mut().filter(|m| m.role == "system") {
            if !first.content.trim().is_empty() {
                first.content.push_str("\n\n");
            }
            first.content.push_str(&joined);
        } else {
            kept.insert(
                0,
                OllamaChatMessage {
                    role: "system".to_string(),
                    content: joined,
                    ..Default::default()
                },
            );
        }
    }

    *messages = kept;
}

fn is_retryable_tool_call_parse_error(err: &OllamaError) -> bool {
    let text = match err {
        OllamaError::HttpStatus { status, body } if *status >= 400 => body.as_str(),
        OllamaError::Api(msg) => msg.as_str(),
        _ => return false,
    };
    let lower = text.to_ascii_lowercase();
    lower.contains("invalid tool call arguments")
        || lower.contains("unexpected end of json input")
        || lower.contains("error parsing tool call")
        || lower.contains("failed to parse tool call")
}

/// When resuming from interrupted history, ensure any trailing `assistant` message
/// that emitted `tool_calls` has matching `tool` response entries before re-calling Ollama.
fn ensure_trailing_tool_call_pairs(messages: &mut Vec<OllamaChatMessage>) {
    let Some(last_asst_idx) = messages.iter().rposition(|m| m.role == "assistant") else {
        return;
    };
    let tool_calls = messages[last_asst_idx].tool_calls.clone();
    if tool_calls.is_empty() {
        return;
    }
    let existing_tool_count = messages[last_asst_idx + 1..]
        .iter()
        .filter(|m| m.role == "tool")
        .count();
    for call in tool_calls.into_iter().skip(existing_tool_count) {
        messages.push(OllamaChatMessage {
            role: "tool".to_string(),
            content: "Previous tool execution was interrupted before completion.".to_string(),
            tool_name: Some(call.function.name),
            tool_call_id: call.id,
            ..Default::default()
        });
    }
}

fn scrub_tool_calls_in_place(tool_calls: &mut [OllamaToolCall], dynamic_secrets: &[&str]) {
    for call in tool_calls {
        call.function = OllamaToolCallFunction {
            name: call.function.name.clone(),
            arguments: scrub_json_value(&call.function.arguments, dynamic_secrets),
        };
    }
}

fn scrub_json_value(val: &Value, dynamic_secrets: &[&str]) -> Value {
    match val {
        Value::String(s) => Value::String(redaction::scrub_with_secrets(s, dynamic_secrets)),
        Value::Array(arr) => Value::Array(
            arr.iter()
                .map(|v| scrub_json_value(v, dynamic_secrets))
                .collect(),
        ),
        Value::Object(map) => {
            let mut out = serde_json::Map::with_capacity(map.len());
            for (k, v) in map {
                out.insert(k.clone(), scrub_json_value(v, dynamic_secrets));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

const COMPACTION_SYSTEM_PROMPT: &str = "\
You are a conversation memory compactor. Summarize the provided conversation into concise, factual Markdown bullet points so the assistant can continue seamlessly.\n\
Keep ONLY critical facts:\n\
- User goals, preferences, rules, and constraints\n\
- Confirmed technical decisions and file paths created/edited\n\
- Commands run, packages installed/removed, and key errors or outcomes\n\
- Active URLs/configurations (never invent or include secrets)\n\
- Open tasks and immediate next steps\n\
Omit greetings, repetition, and verbose raw command dumps. Output only the structured memory summary.";

fn format_message_for_compaction(msg: &Message, dynamic_secrets: &[&str]) -> String {
    let mut out = format!("[#{} {}]", msg.seq, msg.role.as_str());
    if let Some(tname) = &msg.tool_name {
        out.push_str(&format!(" ({tname})"));
    }
    out.push('\n');

    let content = redaction::scrub_with_secrets(&msg.content, dynamic_secrets);
    let trimmed = content.trim();
    if !trimmed.is_empty() {
        // Bound single huge tool dumps slightly while keeping key context
        if trimmed.len() > 4000 {
            let mut end = 4000;
            while !trimmed.is_char_boundary(end) {
                end -= 1;
            }
            out.push_str(&trimmed[..end]);
            out.push_str("\n...[truncated for compaction]...");
        } else {
            out.push_str(trimmed);
        }
    }

    if let Some(tc_json) = &msg.tool_calls_json {
        let scrubbed_tc = redaction::scrub_with_secrets(tc_json, dynamic_secrets);
        out.push_str(&format!("\nTool calls: {scrubbed_tc}"));
    }

    out
}

/// Find the highest `seq` in `uncompacted` (sorted `seq ASC`) where we can safely split
/// without orphaning any `tool` message from its preceding `assistant(tool_calls)` message.
pub fn find_safe_compaction_cutoff(
    uncompacted: &[Message],
    keep_recent_user_turns: usize,
) -> Option<i64> {
    if uncompacted.is_empty() {
        return None;
    }

    if keep_recent_user_turns > 0 {
        let user_indices: Vec<usize> = uncompacted
            .iter()
            .enumerate()
            .filter_map(|(idx, m)| (m.role == MessageRole::User).then_some(idx))
            .collect();
        if user_indices.len() > keep_recent_user_turns {
            let cut_idx = user_indices[user_indices.len() - keep_recent_user_turns];
            if cut_idx > 0 {
                return Some(uncompacted[cut_idx - 1].seq);
            }
        }
    }

    // Fallback (or keep_recent_user_turns == 0): find the latest safe boundary.
    // A message `i` is safe to end compaction at if it does not leave an orphaned `Tool` at `i + 1`
    // and is not an `Assistant` with pending `tool_calls_json`.
    let mut last_safe: Option<i64> = None;
    for i in 0..uncompacted.len() {
        let cur = &uncompacted[i];
        let next_is_tool = uncompacted
            .get(i + 1)
            .is_some_and(|n| n.role == MessageRole::Tool);
        let cur_is_pending_tool_call =
            cur.role == MessageRole::Assistant && cur.tool_calls_json.is_some();

        if !next_is_tool && !cur_is_pending_tool_call {
            // If keep_recent_user_turns == 0, even compacting up to the end is valid;
            // if > 0, avoid compacting the very last message unless no earlier boundary exists.
            if keep_recent_user_turns == 0 || i + 1 < uncompacted.len() {
                last_safe = Some(cur.seq);
            }
        }
    }
    last_safe
}

/// Update `GoalProgress` failure/timeout counters and emit `JobsUpdated` when a background
/// job or `manage_job` call executes.
fn record_goal_tool_outcome(
    parsed: &ParsedToolCall,
    res: &crate::tools::ToolExecutionResult,
    jobs: &JobManager,
    emit: &dyn Fn(AgentUiEvent),
    consecutive_failures: &mut usize,
    iter_timed_out: &mut bool,
    iter_last_failed_tool: &mut Option<String>,
) {
    if res.success {
        *consecutive_failures = 0;
    } else {
        *consecutive_failures += 1;
        *iter_last_failed_tool = Some(parsed.tool_name().to_string());
        if res.command_output.as_ref().is_some_and(|o| o.timed_out) {
            *iter_timed_out = true;
        }
    }
    if matches!(parsed, ParsedToolCall::RunCommand(ref a) if a.background)
        || matches!(parsed, ParsedToolCall::ManageJob(_))
    {
        emit(AgentUiEvent::JobsUpdated(jobs.list(40)));
    }
}

/// Parse `- [ ] title` and `- [x] title` checklist items emitted by the assistant for Goal Progress UI.
pub fn extract_plan_steps(content: &str) -> Vec<GoalStep> {
    let mut steps = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim();
        let body = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
            .unwrap_or("");
        if let Some(rest) = body
            .strip_prefix("[ ] ")
            .or_else(|| body.strip_prefix("[ ]"))
        {
            let title = rest.trim();
            if !title.is_empty() {
                steps.push(GoalStep {
                    title: title.to_string(),
                    done: false,
                });
            }
        } else if let Some(rest) = body
            .strip_prefix("[x] ")
            .or_else(|| body.strip_prefix("[X] "))
        {
            let title = rest.trim();
            if !title.is_empty() {
                steps.push(GoalStep {
                    title: title.to_string(),
                    done: true,
                });
            }
        }
    }
    steps
}

/// Build an ephemeral self-decision hint injected into the next `/api/chat` iteration
/// (never saved to SQLite `messages`) when a tool fails or times out.
pub fn build_decision_hint(
    timed_out: bool,
    consecutive_failures: usize,
    failed_tool: Option<&str>,
) -> Option<String> {
    if timed_out {
        return Some(
            "[Decision Hint: The previous command timed out at the foreground limit. Do NOT repeat it identically. For long/unbounded work (brute-force, cracking, large builds), re-run with run_command(..., background=true) and monitor via manage_job, or narrow the command.]".to_string(),
        );
    }
    if consecutive_failures >= 2 {
        let tool = failed_tool.unwrap_or("tool");
        return Some(format!(
            "[Decision Hint: {consecutive_failures} consecutive failures (last: {tool}). Inspect stderr/`--help`/installed tools and choose a different branch or explain the blocker to the user rather than repeating the failing call.]"
        ));
    }
    None
}

/// Convenience helper for inspecting what `DeviceContext` path would be resolved for a tool.
pub fn resolve_agent_cwd(cwd: &Path) -> PathBuf {
    if cwd.as_os_str().is_empty() {
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
    } else {
        cwd.to_path_buf()
    }
}
