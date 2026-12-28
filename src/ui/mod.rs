pub mod chat_pane;
pub mod drawers;
pub mod markdown;
pub mod sidebar;
pub mod terminal_pane;
pub mod theme;
pub mod top_bar;

use std::collections::HashMap;
use std::panic::AssertUnwindSafe;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Context;
use eframe::glow::{self, HasContext};
use egui::{ColorImage, RichText, TextureHandle, TextureOptions};
use futures_util::FutureExt;
use serde_json::Value;
use tokio::runtime::Runtime;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use crate::agent::prompt::{extract_at_slugs, BASE_SYSTEM_INSTRUCTIONS};
use crate::agent::{
    AgentCompactionConfig, AgentRunner, AgentTurnConfig, AgentTurnOutcome, AgentUiEvent,
    ApprovalRequest, ApprovalResponse, CompactionOutcome, GoalProgress, PtyBridgeCallback,
};
use crate::config::{AppPaths, APP_DISPLAY_NAME, DEFAULT_NUM_CTX, PTY_DEFAULT_COLS, PTY_DEFAULT_ROWS};
use crate::device::{self, DeviceContext, DeviceSliceConfig};
use crate::exec::pty::RepaintCallback;
use crate::exec::{InteractivePty, JobManager, JobSnapshot, JobStatus, PtyConfig, PtyStatus};
use crate::ollama::budget::{
    clamp_num_ctx, estimate_text_tokens, ContextBudgetInput, ContextBudgetReport,
};
use crate::ollama::types::{
    OllamaClientSettings, PsResponse, ShowResponse, TagsResponse,
};
use crate::ollama::vision::{process_image_file, ProcessedImage};
use crate::ollama::OllamaClient;
use crate::redaction;
use crate::safety::{classify_command, RiskTier, SafetyPolicyConfig};
use crate::storage::models::{
    Attachment, CommandChannel, CommandDecision, CommandLog, CommandLogFilter, KnowledgeEntry,
    KnowledgeMode, KnowledgeScope, Message, MessageRole, NewAttachment, NewCommandLog, NewKnowledgeEntry,
    NewProfile, Profile, SafetyMode, Thread, UpdateKnowledgeEntry,
};
use crate::storage::Database;
use crate::tools::ToolRegistry;

use drawers::{KnowledgeEditorDraft, SettingsDraft, ThinkChoice};
use terminal_pane::TerminalPaneState;
use theme::{AppTheme, ThemeMode};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConnectionStatus {
    Disconnected,
    Connecting,
    Connected,
    Error(String),
}

#[derive(Debug, Clone)]
pub struct NewProfileDraft {
    pub name: String,
    pub base_url: String,
}

#[derive(Debug, Clone)]
pub struct LiveToolCard {
    pub call_id: Option<String>,
    pub tool_name: String,
    pub arguments: Value,
    pub result: Option<(bool, String, Option<CommandDecision>)>,
}

#[derive(Debug, Clone)]
pub struct StreamingTurnState {
    pub started_at: Instant,
    pub thinking: String,
    pub content: String,
    pub tool_cards: Vec<LiveToolCard>,
}

impl Default for StreamingTurnState {
    fn default() -> Self {
        Self {
            started_at: Instant::now(),
            thinking: String::new(),
            content: String::new(),
            tool_cards: Vec::new(),
        }
    }
}

pub struct PendingApprovalUi {
    pub call_id: Option<String>,
    pub tool_name: String,
    pub arguments: Value,
    pub reason: String,
    pub risk: RiskTier,
    pub original_command: String,
    pub command_draft: String,
    pub diff_preview: Option<String>,
    pub reject_reason_draft: String,
    pub responder: Option<tokio::sync::oneshot::Sender<ApprovalResponse>>,
}

impl PendingApprovalUi {
    fn from_request(req: ApprovalRequest) -> Self {
        let orig = req.editable_command.clone().unwrap_or_default();
        Self {
            call_id: req.call_id,
            tool_name: req.tool_name,
            arguments: req.arguments,
            reason: req.reason,
            risk: req.risk,
            original_command: orig.clone(),
            command_draft: orig,
            diff_preview: req.diff_preview,
            reject_reason_draft: String::new(),
            responder: Some(req.responder),
        }
    }
}

pub struct PendingVisionImage {
    pub original_name: String,
    pub processed: ProcessedImage,
    pub texture: Option<TextureHandle>,
}

#[derive(Debug, Clone)]
pub(crate) enum UiAction {
    SwitchProfile(String),
    CreateProfile { name: String, base_url: String },
    DeleteProfile(String),
    SaveProfileSettings,
    ReconnectOllama,
    PasteUrlAndReconnect,
    SelectModel(String),
    RefreshShow,
    RefreshPs,
    SetSafetyMode(SafetyMode),
    SetCwd(PathBuf),
    PickCwdFolder,
    ToggleTheme,
    NewThread,
    SelectThread(String),
    RenameThread(String, String),
    DeleteThread(String),
    ToggleKnowledgeEnabled(String, bool),
    SaveKnowledgeEntry,
    DeleteKnowledgeEntry(String),
    SearchKnowledgeFts(String),
    SendMessage,
    RetryLastTurn,
    CompactThreadMemory,
    SetThinkChoice(ThinkChoice),
    ToggleToolsEnabled(bool),
    ToggleEnterToSend(bool),
    CancelTurn,
    RespondApproval(ApprovalResponse),
    ContinueTurbo,
    SwitchToReviewFromBreaker,
    RunInInteractiveTerminal(String),
    PickVisionImage,
    AddVisionImagePath(PathBuf),
    RemovePendingImage(usize),
    RestartPty,
    SendTerminalTailToChat(usize),
    SendTerminalSelectionToChat(String),
    CopyToClipboard(String),
    PasteFromClipboardToPty,
    RefreshDeviceContext,
    SaveDeviceSlices,
    RefreshCommandLogs,
    RefreshJobs,
    StopBackgroundJob(String),
    SendJobTailToChat(String),
    Toast(String),
}

enum UiAsyncEvent {
    ProbeCompleted {
        base_url: String,
        tags: Result<TagsResponse, String>,
        ps: Result<PsResponse, String>,
    },
    ShowLoaded {
        model: String,
        result: Result<ShowResponse, String>,
    },
    PsLoaded(Result<PsResponse, String>),
    FolderPicked(Result<Option<PathBuf>, String>),
    ImageFilePicked(Result<Option<PathBuf>, String>),
    ImageProcessed {
        original_name: String,
        result: Result<ProcessedImage, String>,
    },
    KnowledgeFtsResults(Result<Vec<KnowledgeEntry>, String>),
    TurnFinished {
        outcome: Result<AgentTurnOutcome, String>,
        pending_images: Vec<(String, ProcessedImage)>,
    },
    CompactionFinished(Result<CompactionOutcome, String>),
}

#[derive(Debug, Clone)]
struct StatusToast {
    message: String,
    expires_at: Instant,
}

pub struct OllamaTermApp {
    paths: AppPaths,
    db: Database,
    runtime: Arc<Runtime>,
    egui_ctx: egui::Context,

    // Smoke & GL telemetry
    smoke_headless: bool,
    frame_count: u32,
    gl_logged: bool,
    close_sent: bool,

    // Theme & panel visibility
    theme_mode: ThemeMode,
    show_settings: bool,
    show_device: bool,
    show_rules: bool,
    show_logs: bool,
    show_jobs: bool,
    show_terminal: bool,

    // Profiles, Threads, Messages, Attachments
    profiles: Vec<Profile>,
    active_profile: Profile,
    new_profile_draft: Option<NewProfileDraft>,
    base_url_input: String,
    threads: Vec<Thread>,
    active_thread: Thread,
    renaming_thread_id: Option<String>,
    rename_thread_draft: String,
    messages: Vec<Message>,
    attachments_by_msg: HashMap<String, Vec<Attachment>>,
    thumbnail_textures: HashMap<String, TextureHandle>,

    // Ollama client & introspection
    client: Option<OllamaClient>,
    connection_status: ConnectionStatus,
    tags: TagsResponse,
    active_model: String,
    show_cache: HashMap<String, ShowResponse>,
    ps: Option<PsResponse>,
    show_loading: bool,
    ps_loading: bool,
    settings_draft: SettingsDraft,

    // Device & Budget
    cwd: PathBuf,
    cwd_input: String,
    device_slices: DeviceSliceConfig,
    device_context: DeviceContext,
    device_preview: String,
    live_budget: ContextBudgetReport,

    // Knowledge
    all_knowledge: Vec<KnowledgeEntry>,
    always_on_entries: Vec<KnowledgeEntry>,
    always_on_total_tokens: i64,
    knowledge_editor: KnowledgeEditorDraft,
    knowledge_fts_query: String,
    knowledge_fts_results: Vec<KnowledgeEntry>,

    // Command Audit Logs
    command_logs: Vec<CommandLog>,
    log_filter_channel: Option<CommandChannel>,
    log_filter_decision: Option<CommandDecision>,
    log_filter_search: String,

    // Chat Composer & Agent Turn State
    composer_text: String,
    at_picker_open: bool,
    tools_enabled: bool,
    enter_to_send: bool,
    last_user_prompt: Option<String>,
    show_manual_image_input: bool,
    manual_image_path: String,
    pending_images: Vec<PendingVisionImage>,
    safety_policy: SafetyPolicyConfig,
    streaming: Option<StreamingTurnState>,
    goal_progress: Option<GoalProgress>,
    pending_approval: Option<PendingApprovalUi>,
    circuit_breaker_reason: Option<String>,
    blocked_notice: Option<String>,
    turn_error: Option<String>,
    is_compacting: bool,
    capability_notices: Vec<String>,
    active_cancel: Option<CancellationToken>,
    agent_rx: Option<mpsc::UnboundedReceiver<AgentUiEvent>>,

    // Async UI event channel
    async_tx: mpsc::UnboundedSender<UiAsyncEvent>,
    async_rx: mpsc::UnboundedReceiver<UiAsyncEvent>,

    // Background Jobs
    job_manager: JobManager,
    bg_jobs: Vec<JobSnapshot>,
    last_jobs_refresh: Instant,

    // Interactive PTY
    pty: Option<InteractivePty>,
    pty_error: Option<String>,
    pty_bridge_tx: mpsc::UnboundedSender<String>,
    pty_bridge_rx: mpsc::UnboundedReceiver<String>,
    terminal_state: TerminalPaneState,

    // Status Toast
    toast: Option<StatusToast>,
}

impl OllamaTermApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        paths: AppPaths,
        smoke_headless: bool,
    ) -> anyhow::Result<Self> {
        egui_extras::install_image_loaders(&cc.egui_ctx);
        let theme_mode = ThemeMode::Dark;
        theme::configure_fonts_and_style(&cc.egui_ctx, theme_mode);

        let runtime = Arc::new(
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .thread_name("ota-tokio")
                .build()
                .context("failed to initialize Tokio runtime")?,
        );

        let db = Database::open(&paths.db_path, &paths.attachments_dir)
            .context("failed to open SQLite database")?;
        let active_profile = db.ensure_default_profile()?;
        let profiles = db.list_profiles()?;

        let mut threads = db.list_threads_for_profile(&active_profile.id)?;
        if threads.is_empty() {
            let initial = db.create_thread(&active_profile.id, "New Chat", None)?;
            threads.push(initial);
        }
        let active_thread = threads[0].clone();
        let messages = db.list_messages(&active_thread.id)?;

        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let cwd_input = cwd.to_string_lossy().into_owned();
        let device_slices = serde_json::from_str::<DeviceSliceConfig>(
            &active_profile.device_slices_json,
        )
        .unwrap_or_default();
        let device_context = device::collect(&cwd, &device_slices);
        let secrets = active_profile.dynamic_secrets();
        let secret_refs: Vec<&str> = secrets.iter().map(String::as_str).collect();
        let device_preview =
            device::render_device_context(&device_context, &device_slices, &secret_refs);

        let active_model = active_thread
            .model_override
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| active_profile.default_model.clone());
        let base_url_input = active_profile.base_url.clone();
        let settings_draft = SettingsDraft::from_profile(&active_profile);

        let client = OllamaClient::from_profile(&active_profile).ok();

        let (async_tx, async_rx) = mpsc::unbounded_channel();

        // Spawn Interactive PTY with UI repaint wakeup
        let repaint_ctx = cc.egui_ctx.clone();
        let repaint_cb: RepaintCallback = Arc::new(move || {
            repaint_ctx.request_repaint();
        });
        let pty_cfg = PtyConfig {
            rows: PTY_DEFAULT_ROWS,
            cols: PTY_DEFAULT_COLS,
            cwd: cwd.clone(),
            shell: None,
            tail_capacity: crate::config::PTY_RING_BUFFER_LINES,
            dynamic_secrets: secrets.clone(),
        };
        let (pty, pty_error) = match InteractivePty::spawn(pty_cfg, Some(repaint_cb)) {
            Ok(p) => (Some(p), None),
            Err(err) => {
                warn!("failed to spawn initial interactive PTY: {err:#}");
                (None, Some(redaction::scrub_with_secrets(&format!("{err:#}"), &secret_refs)))
            }
        };
        let (pty_bridge_tx, pty_bridge_rx) = mpsc::unbounded_channel();

        let mut app = Self {
            paths,
            db,
            runtime,
            egui_ctx: cc.egui_ctx.clone(),
            smoke_headless,
            frame_count: 0,
            gl_logged: false,
            close_sent: false,
            theme_mode,
            show_settings: false,
            show_device: false,
            show_rules: false,
            show_logs: false,
            show_jobs: false,
            show_terminal: true,
            profiles,
            active_profile,
            new_profile_draft: None,
            base_url_input,
            threads,
            active_thread,
            renaming_thread_id: None,
            rename_thread_draft: String::new(),
            messages,
            attachments_by_msg: HashMap::new(),
            thumbnail_textures: HashMap::new(),
            client,
            connection_status: ConnectionStatus::Disconnected,
            tags: TagsResponse::default(),
            active_model,
            show_cache: HashMap::new(),
            ps: None,
            show_loading: false,
            ps_loading: false,
            settings_draft,
            cwd,
            cwd_input,
            device_slices,
            device_context,
            device_preview,
            live_budget: ContextBudgetInput::default().evaluate(),
            all_knowledge: Vec::new(),
            always_on_entries: Vec::new(),
            always_on_total_tokens: 0,
            knowledge_editor: KnowledgeEditorDraft::default(),
            knowledge_fts_query: String::new(),
            knowledge_fts_results: Vec::new(),
            command_logs: Vec::new(),
            log_filter_channel: None,
            log_filter_decision: None,
            log_filter_search: String::new(),
            composer_text: String::new(),
            at_picker_open: false,
            tools_enabled: true,
            enter_to_send: true,
            last_user_prompt: None,
            show_manual_image_input: false,
            manual_image_path: String::new(),
            pending_images: Vec::new(),
            safety_policy: SafetyPolicyConfig::default(),
            streaming: None,
            goal_progress: None,
            pending_approval: None,
            circuit_breaker_reason: None,
            blocked_notice: None,
            turn_error: None,
            is_compacting: false,
            capability_notices: Vec::new(),
            active_cancel: None,
            agent_rx: None,
            async_tx,
            async_rx,
            job_manager: JobManager::new(),
            bg_jobs: Vec::new(),
            last_jobs_refresh: Instant::now(),
            pty,
            pty_error,
            pty_bridge_tx,
            pty_bridge_rx,
            terminal_state: TerminalPaneState::default(),
            toast: None,
        };

        app.reload_attachments_for_current_messages();
        app.reload_knowledge();
        app.reload_command_logs();
        app.recompute_budget();

        if !smoke_headless {
            app.trigger_reconnect();
        }

        Ok(app)
    }

    fn set_toast(&mut self, msg: impl Into<String>) {
        let secrets = self.active_profile.dynamic_secrets();
        let refs: Vec<&str> = secrets.iter().map(String::as_str).collect();
        let clean = redaction::scrub_with_secrets(&msg.into(), &refs);
        self.toast = Some(StatusToast {
            message: clean,
            expires_at: Instant::now() + Duration::from_secs(6),
        });
    }

    fn active_show(&self) -> Option<&ShowResponse> {
        self.show_cache.get(&self.active_model)
    }

    fn active_client_settings(&self) -> OllamaClientSettings {
        serde_json::from_str::<OllamaClientSettings>(&self.active_profile.ollama_options_json)
            .unwrap_or_default()
            .normalized()
    }

    fn reload_knowledge(&mut self) {
        self.all_knowledge = self.db.list_knowledge_entries().unwrap_or_default();
        let os_scope = KnowledgeScope::current_os();
        // Keep all always_on entries in scope (even disabled ones so user can toggle them on/off in sidebar)
        let mut always_on = Vec::new();
        let mut total_enabled_tokens = 0i64;
        for e in &self.all_knowledge {
            let in_scope = e.scope == KnowledgeScope::Global
                || (e.scope == KnowledgeScope::Profile
                    && e.profile_id.as_deref() == Some(self.active_profile.id.as_str()))
                || e.scope == os_scope;
            if in_scope && e.mode == KnowledgeMode::AlwaysOn {
                if e.enabled {
                    total_enabled_tokens += e.token_estimate;
                }
                always_on.push(e.clone());
            }
        }
        always_on.sort_by(|a, b| a.slug.cmp(&b.slug));
        self.always_on_entries = always_on;
        self.always_on_total_tokens = total_enabled_tokens;
    }

    fn scoped_knowledge_entries(&self) -> Vec<KnowledgeEntry> {
        let os_scope = KnowledgeScope::current_os();
        self.all_knowledge
            .iter()
            .filter(|e| {
                e.scope == KnowledgeScope::Global
                    || (e.scope == KnowledgeScope::Profile
                        && e.profile_id.as_deref() == Some(self.active_profile.id.as_str()))
                    || e.scope == os_scope
            })
            .cloned()
            .collect()
    }

    fn reload_command_logs(&mut self) {
        let filter = CommandLogFilter {
            thread_id: None,
            channel: self.log_filter_channel,
            decision: self.log_filter_decision,
            search_text: if self.log_filter_search.trim().is_empty() {
                None
            } else {
                Some(self.log_filter_search.clone())
            },
            limit: Some(250),
            offset: None,
        };
        self.command_logs = self.db.query_command_logs(&filter).unwrap_or_default();
    }

    fn reload_attachments_for_current_messages(&mut self) {
        self.attachments_by_msg.clear();
        for msg in &self.messages {
            if msg.role == crate::storage::models::MessageRole::User {
                if let Ok(atts) = self.db.list_attachments_for_message(&msg.id) {
                    if !atts.is_empty() {
                        for att in &atts {
                            if !self.thumbnail_textures.contains_key(&att.id) {
                                let abs = self.db.attachment_abs_path(&att.rel_path);
                                if let Ok(bytes) = std::fs::read(&abs) {
                                    if let Some(tex) = decode_texture(&self.egui_ctx, &att.id, &bytes) {
                                        self.thumbnail_textures.insert(att.id.clone(), tex);
                                    }
                                }
                            }
                        }
                        self.attachments_by_msg.insert(msg.id.clone(), atts);
                    }
                }
            }
        }
    }

    fn refresh_device_context(&mut self) {
        self.device_context = device::collect(&self.cwd, &self.device_slices);
        let secrets = self.active_profile.dynamic_secrets();
        let refs: Vec<&str> = secrets.iter().map(String::as_str).collect();
        self.device_preview =
            device::render_device_context(&self.device_context, &self.device_slices, &refs);
    }

    fn recompute_budget(&mut self) {
        let base_system_tokens = estimate_text_tokens(BASE_SYSTEM_INSTRUCTIONS)
            .saturating_add(estimate_text_tokens(&self.active_profile.system_prompt));
        let device_context_tokens = estimate_text_tokens(&self.device_preview);
        let always_on_rules_tokens =
            u32::try_from(self.always_on_total_tokens.max(0)).unwrap_or(u32::MAX);

        let slugs = extract_at_slugs(&self.composer_text);
        let mut attached_knowledge_tokens = 0u32;
        if !slugs.is_empty() {
            let scoped = self.scoped_knowledge_entries();
            for slug in slugs {
                if let Some(entry) = scoped.iter().find(|e| e.enabled && e.slug == slug) {
                    attached_knowledge_tokens = attached_knowledge_tokens
                        .saturating_add(u32::try_from(entry.token_estimate.max(0)).unwrap_or(0));
                }
            }
        }

        let show = self.active_show();
        let tools_enabled = self.tools_enabled && show.map_or(true, |s| s.supports_tools());
        let tool_schema_tokens = if tools_enabled {
            ToolRegistry::schema_token_estimate()
        } else {
            0
        };

        let mut conversation_history_tokens =
            u32::try_from(self.active_thread.compacted_token_estimate.max(0)).unwrap_or(0);
        for msg in &self.messages {
            if msg.seq <= self.active_thread.compacted_until_seq {
                continue;
            }
            let est = u32::try_from(msg.token_estimate.max(0)).unwrap_or(0);
            let add = if est > 0 {
                est
            } else {
                estimate_text_tokens(&msg.content)
            };
            conversation_history_tokens = conversation_history_tokens.saturating_add(add);
        }
        if !self.composer_text.is_empty() {
            conversation_history_tokens = conversation_history_tokens
                .saturating_add(estimate_text_tokens(&self.composer_text));
        }

        let settings = self.active_client_settings();
        let requested_ctx = settings.options.num_ctx.unwrap_or(DEFAULT_NUM_CTX);
        let effective_num_ctx = clamp_num_ctx(requested_ctx, show);
        let serving_context_length = show.and_then(|s| s.serving_context_length);

        self.live_budget = ContextBudgetInput {
            base_system_tokens,
            device_context_tokens,
            always_on_rules_tokens,
            attached_knowledge_tokens,
            tool_schema_tokens,
            conversation_history_tokens,
            effective_num_ctx,
            serving_context_length,
        }
        .evaluate();
    }

    fn trigger_reconnect(&mut self) {
        let trimmed = self.base_url_input.trim().to_string();
        if trimmed != self.active_profile.base_url {
            self.active_profile.base_url = trimmed.clone();
            self.settings_draft.base_url = trimmed.clone();
            if let Ok(updated) = self.db.update_profile(&self.active_profile) {
                self.active_profile = updated;
                self.profiles = self.db.list_profiles().unwrap_or_else(|_| vec![self.active_profile.clone()]);
            }
        }

        match OllamaClient::from_profile(&self.active_profile) {
            Ok(client) => {
                let base_url = client.base_url().to_string();
                self.client = Some(client.clone());
                self.connection_status = ConnectionStatus::Connecting;
                let tx = self.async_tx.clone();
                let ctx = self.egui_ctx.clone();
                self.runtime.spawn(async move {
                    let tags = client.tags().await.map_err(|e| client.scrub(&e.to_string()));
                    let ps = client.ps().await.map_err(|e| client.scrub(&e.to_string()));
                    let _ = tx.send(UiAsyncEvent::ProbeCompleted { base_url, tags, ps });
                    ctx.request_repaint();
                });
            }
            Err(err) => {
                let secrets = self.active_profile.dynamic_secrets();
                let refs: Vec<&str> = secrets.iter().map(String::as_str).collect();
                let msg = redaction::scrub_with_secrets(&err.to_string(), &refs);
                self.client = None;
                self.connection_status = ConnectionStatus::Error(msg.clone());
                self.set_toast(format!("Invalid Ollama configuration: {msg}"));
            }
        }
    }

    fn trigger_show(&mut self, model: String) {
        let trimmed = model.trim().to_string();
        if trimmed.is_empty() {
            return;
        }
        let Some(client) = self.client.clone() else {
            return;
        };
        self.show_loading = true;
        let tx = self.async_tx.clone();
        let ctx = self.egui_ctx.clone();
        self.runtime.spawn(async move {
            let result = client
                .show(&trimmed, Some(false))
                .await
                .map_err(|e| client.scrub(&e.to_string()));
            let _ = tx.send(UiAsyncEvent::ShowLoaded {
                model: trimmed,
                result,
            });
            ctx.request_repaint();
        });
    }

    fn trigger_ps(&mut self) {
        let Some(client) = self.client.clone() else {
            return;
        };
        self.ps_loading = true;
        let tx = self.async_tx.clone();
        let ctx = self.egui_ctx.clone();
        self.runtime.spawn(async move {
            let result = client.ps().await.map_err(|e| client.scrub(&e.to_string()));
            let _ = tx.send(UiAsyncEvent::PsLoaded(result));
            ctx.request_repaint();
        });
    }

    fn switch_profile(&mut self, profile_id: &str) {
        let Some(prof) = self.profiles.iter().find(|p| p.id == profile_id).cloned() else {
            return;
        };
        self.active_profile = prof;
        self.base_url_input = self.active_profile.base_url.clone();
        self.settings_draft = SettingsDraft::from_profile(&self.active_profile);
        self.device_slices = serde_json::from_str::<DeviceSliceConfig>(
            &self.active_profile.device_slices_json,
        )
        .unwrap_or_default();

        let mut threads = self
            .db
            .list_threads_for_profile(&self.active_profile.id)
            .unwrap_or_default();
        if threads.is_empty() {
            if let Ok(t) = self.db.create_thread(&self.active_profile.id, "New Chat", None) {
                threads.push(t);
            }
        }
        self.threads = threads;
        if let Some(first) = self.threads.first().cloned() {
            self.active_thread = first;
            self.messages = self.db.list_messages(&self.active_thread.id).unwrap_or_default();
        } else {
            self.messages.clear();
        }

        self.active_model = self
            .active_thread
            .model_override
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| self.active_profile.default_model.clone());

        self.reload_attachments_for_current_messages();
        self.reload_knowledge();
        self.refresh_device_context();
        self.recompute_budget();
        self.turn_error = None;
        self.trigger_reconnect();
    }

    fn poll_async_events(&mut self) {
        while let Ok(ev) = self.async_rx.try_recv() {
            match ev {
                UiAsyncEvent::ProbeCompleted { base_url, tags, ps } => {
                    if base_url != self.active_profile.base_url.trim_end_matches('/') {
                        continue;
                    }
                    match tags {
                        Ok(t) => {
                            self.tags = t;
                            self.connection_status = ConnectionStatus::Connected;
                            if self.active_model.trim().is_empty() {
                                if let Some(first) = self.tags.models.first() {
                                    self.active_model = first.name.clone();
                                    self.active_profile.default_model = first.name.clone();
                                    self.settings_draft.default_model = first.name.clone();
                                    let _ = self.db.update_profile(&self.active_profile);
                                }
                            }
                            if !self.active_model.trim().is_empty() {
                                self.trigger_show(self.active_model.clone());
                            }
                        }
                        Err(err) => {
                            self.connection_status = ConnectionStatus::Error(err.clone());
                            self.set_toast(format!("Ollama probe failed: {err}"));
                        }
                    }
                    if let Ok(ps_ok) = ps {
                        self.ps = Some(ps_ok);
                    }
                    self.recompute_budget();
                }

                UiAsyncEvent::ShowLoaded { model, result } => {
                    self.show_loading = false;
                    match result {
                        Ok(show) => {
                            self.show_cache.insert(model, show);
                            self.recompute_budget();
                        }
                        Err(err) => {
                            self.set_toast(format!("/api/show failed for {model}: {err}"));
                        }
                    }
                }

                UiAsyncEvent::PsLoaded(res) => {
                    self.ps_loading = false;
                    match res {
                        Ok(ps) => self.ps = Some(ps),
                        Err(err) => self.set_toast(format!("/api/ps failed: {err}")),
                    }
                }

                UiAsyncEvent::FolderPicked(Ok(Some(path))) => {
                    self.cwd = path;
                    self.cwd_input = self.cwd.to_string_lossy().into_owned();
                    self.refresh_device_context();
                    self.recompute_budget();
                    self.set_toast(format!("CWD set to {}", self.cwd.display()));
                }
                UiAsyncEvent::FolderPicked(Ok(None)) => {}
                UiAsyncEvent::FolderPicked(Err(err)) => {
                    self.set_toast(format!(
                        "Folder picker unavailable ({err}); edit CWD path directly in the top bar."
                    ));
                }

                UiAsyncEvent::ImageFilePicked(Ok(Some(path))) => {
                    self.spawn_process_image(path);
                }
                UiAsyncEvent::ImageFilePicked(Ok(None)) => {}
                UiAsyncEvent::ImageFilePicked(Err(err)) => {
                    self.show_manual_image_input = true;
                    self.set_toast(format!(
                        "File picker unavailable ({err}); use manual image path or drag-and-drop."
                    ));
                }

                UiAsyncEvent::ImageProcessed {
                    original_name,
                    result,
                } => match result {
                    Ok(processed) => {
                        let tex = decode_texture(
                            &self.egui_ctx,
                            &format!("pending_{}", processed.sha256),
                            &processed.encoded_bytes,
                        );
                        self.pending_images.push(PendingVisionImage {
                            original_name,
                            processed,
                            texture: tex,
                        });
                    }
                    Err(err) => {
                        self.set_toast(format!("Failed to attach image '{original_name}': {err}"));
                    }
                },

                UiAsyncEvent::KnowledgeFtsResults(res) => match res {
                    Ok(entries) => self.knowledge_fts_results = entries,
                    Err(err) => self.set_toast(format!("FTS5 search error: {err}")),
                },

                UiAsyncEvent::TurnFinished {
                    outcome,
                    pending_images,
                } => {
                    self.streaming = None;
                    self.goal_progress = None;
                    self.pending_approval = None;
                    self.active_cancel = None;
                    self.agent_rx = None;
                    self.is_compacting = false;
                    self.bg_jobs = self.job_manager.list(40);

                    if let Ok(out) = &outcome {
                        if !pending_images.is_empty() {
                            for (orig_name, img) in pending_images {
                                let _ = self.db.save_attachment(
                                    NewAttachment {
                                        message_id: Some(out.user_message_id.clone()),
                                        mime_type: img.mime_type,
                                        original_name: orig_name,
                                        width: i64::from(img.width),
                                        height: i64::from(img.height),
                                        ext: img.ext,
                                    },
                                    &img.encoded_bytes,
                                );
                            }
                        }
                    } else if let Err(err) = outcome {
                        self.turn_error = Some(err.clone());
                        self.set_toast(format!("Agent turn failed: {err}"));
                    }

                    if let Ok(Some(fresh)) = self.db.get_thread(&self.active_thread.id) {
                        self.active_thread = fresh;
                    }
                    self.threads = self
                        .db
                        .list_threads_for_profile(&self.active_profile.id)
                        .unwrap_or_default();
                    self.messages = self
                        .db
                        .list_messages(&self.active_thread.id)
                        .unwrap_or_default();
                    self.reload_attachments_for_current_messages();
                    self.reload_command_logs();
                    self.recompute_budget();
                    self.trigger_ps();
                }

                UiAsyncEvent::CompactionFinished(res) => {
                    self.is_compacting = false;
                    self.active_cancel = None;
                    match res {
                        Ok(outcome) => {
                            self.active_thread = outcome.thread;
                            self.threads = self
                                .db
                                .list_threads_for_profile(&self.active_profile.id)
                                .unwrap_or_default();
                            self.recompute_budget();
                            self.set_toast(format!(
                                "Compacted {} message(s) into {} memory tokens.",
                                outcome.compacted_count, outcome.summary_tokens
                            ));
                        }
                        Err(err) => {
                            self.turn_error = Some(format!("Compaction failed: {err}"));
                            self.set_toast(format!("Compaction failed: {err}"));
                        }
                    }
                }
            }
        }
    }

    fn poll_agent_events(&mut self) {
        let Some(mut rx) = self.agent_rx.take() else {
            return;
        };

        let mut keep_rx = true;
        while let Ok(ev) = rx.try_recv() {
            match ev {
                AgentUiEvent::ThinkingDelta(delta) => {
                    let st = self.streaming.get_or_insert_with(StreamingTurnState::default);
                    st.thinking.push_str(&delta);
                }
                AgentUiEvent::ContentDelta(delta) => {
                    let st = self.streaming.get_or_insert_with(StreamingTurnState::default);
                    st.content.push_str(&delta);
                }
                AgentUiEvent::ToolCallStarted {
                    call_id,
                    tool_name,
                    arguments,
                } => {
                    let st = self.streaming.get_or_insert_with(StreamingTurnState::default);
                    st.tool_cards.push(LiveToolCard {
                        call_id,
                        tool_name,
                        arguments,
                        result: None,
                    });
                }
                AgentUiEvent::ToolCallCompleted {
                    call_id,
                    tool_name,
                    success,
                    output,
                    decision,
                } => {
                    let st = self.streaming.get_or_insert_with(StreamingTurnState::default);
                    if let Some(card) = st.tool_cards.iter_mut().rev().find(|c| {
                        c.result.is_none()
                            && ((call_id.is_some() && c.call_id == call_id)
                                || c.tool_name == tool_name)
                    }) {
                        card.result = Some((success, output, decision));
                    }
                    self.reload_command_logs();
                }
                AgentUiEvent::ApprovalRequired(req) => {
                    self.pending_approval = Some(PendingApprovalUi::from_request(req));
                }
                AgentUiEvent::CircuitBreakerTripped { reason } => {
                    self.circuit_breaker_reason = Some(reason);
                }
                AgentUiEvent::Blocked { tool_name, reason } => {
                    self.blocked_notice = Some(format!("{tool_name}: {reason}"));
                }
                AgentUiEvent::CapabilityNotice(msg) => {
                    self.capability_notices.push(msg);
                }
                AgentUiEvent::CompactingStarted {
                    manual: _,
                    utilization_pct,
                } => {
                    self.is_compacting = true;
                    self.set_toast(format!(
                        "Context at {utilization_pct}% — compacting older turns into memory..."
                    ));
                }
                AgentUiEvent::Compacted {
                    compacted_until_seq: _,
                    compacted_count,
                    summary_tokens,
                } => {
                    self.is_compacting = false;
                    if let Ok(Some(fresh)) = self.db.get_thread(&self.active_thread.id) {
                        self.active_thread = fresh;
                    }
                    self.recompute_budget();
                    self.set_toast(format!(
                        "Auto-compacted {compacted_count} message(s) into {summary_tokens} memory tokens."
                    ));
                }
                AgentUiEvent::BudgetUpdated(report) => {
                    self.live_budget = report;
                }
                AgentUiEvent::GoalProgressUpdated(gp) => {
                    self.goal_progress = Some(gp);
                }
                AgentUiEvent::JobsUpdated(jobs) => {
                    self.bg_jobs = jobs;
                }
                AgentUiEvent::StreamRetryReset { notice } => {
                    if let Some(stream) = &mut self.streaming {
                        stream.thinking.clear();
                        stream.content.clear();
                        stream.tool_cards.clear();
                        stream.started_at = Instant::now();
                    }
                    self.capability_notices.push(notice);
                }
                AgentUiEvent::TurnComplete { .. } => {
                    self.streaming = None;
                    self.goal_progress = None;
                    self.pending_approval = None;
                }
                AgentUiEvent::Cancelled => {
                    self.streaming = None;
                    self.goal_progress = None;
                    self.pending_approval = None;
                    self.set_toast("Agent turn cancelled.");
                    keep_rx = false;
                }
                AgentUiEvent::Error(err) => {
                    self.streaming = None;
                    self.goal_progress = None;
                    self.pending_approval = None;
                    self.turn_error = Some(err.clone());
                    self.set_toast(format!("Agent error: {err}"));
                    keep_rx = false;
                }
            }
        }

        if keep_rx {
            self.agent_rx = Some(rx);
        }
    }

    fn handle_actions(&mut self, actions: Vec<UiAction>) {
        for action in actions {
            match action {
                UiAction::SwitchProfile(id) => self.switch_profile(&id),

                UiAction::CreateProfile { name, base_url } => {
                    let clean_url = if base_url.trim().is_empty() {
                        crate::config::DEFAULT_BASE_URL.to_string()
                    } else {
                        base_url
                    };
                    match self.db.create_profile(NewProfile {
                        name,
                        base_url: clean_url,
                        auth_bearer_token: None,
                        custom_headers_json: "{}".into(),
                        default_model: String::new(),
                        safety_mode: SafetyMode::Review,
                        system_prompt: String::new(),
                        ollama_options_json: "{}".into(),
                        device_slices_json: "{}".into(),
                    }) {
                        Ok(created) => {
                            self.profiles = self.db.list_profiles().unwrap_or_default();
                            self.switch_profile(&created.id);
                        }
                        Err(err) => self.set_toast(format!("Failed to create profile: {err:#}")),
                    }
                }

                UiAction::DeleteProfile(id) => {
                    if self.profiles.len() <= 1 {
                        self.set_toast("Cannot delete the last profile.");
                        continue;
                    }
                    if let Err(err) = self.db.delete_profile(&id) {
                        self.set_toast(format!("Failed to delete profile: {err:#}"));
                        continue;
                    }
                    self.profiles = self.db.list_profiles().unwrap_or_default();
                    if let Some(next_id) = self.profiles.first().map(|p| p.id.clone()) {
                        self.switch_profile(&next_id);
                    }
                }

                UiAction::SaveProfileSettings => {
                    let show_clone = self.active_show().cloned();
                    match self.settings_draft.build_client_settings(show_clone.as_ref()) {
                        Ok(client_settings) => {
                            if serde_json::from_str::<std::collections::BTreeMap<String, String>>(
                                &self.settings_draft.custom_headers_json,
                            )
                            .is_err()
                            {
                                self.settings_draft.validation_error =
                                    Some("custom_headers_json must be a JSON object of string->string".into());
                                continue;
                            }
                            self.settings_draft.validation_error = None;

                            let mut updated = self.active_profile.clone();
                            updated.name = self.settings_draft.name.trim().to_string();
                            updated.base_url = self.settings_draft.base_url.trim().to_string();
                            updated.auth_bearer_token = if self.settings_draft.auth_bearer_token.trim().is_empty() {
                                None
                            } else {
                                Some(self.settings_draft.auth_bearer_token.trim().to_string())
                            };
                            updated.custom_headers_json =
                                self.settings_draft.custom_headers_json.clone();
                            updated.default_model = self.settings_draft.default_model.trim().to_string();
                            updated.system_prompt = self.settings_draft.system_prompt.clone();
                            updated.ollama_options_json = serde_json::to_string(&client_settings)
                                .unwrap_or_else(|_| "{}".into());

                            match self.db.update_profile(&updated) {
                                Ok(saved) => {
                                    self.active_profile = saved;
                                    self.base_url_input = self.active_profile.base_url.clone();
                                    if !self.active_profile.default_model.is_empty()
                                        && self.active_model.trim().is_empty()
                                    {
                                        self.active_model = self.active_profile.default_model.clone();
                                    }
                                    self.profiles = self.db.list_profiles().unwrap_or_default();
                                    self.client = OllamaClient::from_profile(&self.active_profile).ok();
                                    self.refresh_device_context();
                                    self.recompute_budget();
                                    self.set_toast("Saved profile settings.");
                                }
                                Err(err) => {
                                    self.settings_draft.validation_error = Some(format!("{err:#}"));
                                }
                            }
                        }
                        Err(err) => {
                            self.settings_draft.validation_error = Some(err);
                        }
                    }
                }

                UiAction::ReconnectOllama => self.trigger_reconnect(),

                UiAction::PasteUrlAndReconnect => {
                    match arboard::Clipboard::new().and_then(|mut cb| cb.get_text()) {
                        Ok(text) => {
                            let trimmed = text.trim().to_string();
                            if trimmed.is_empty() {
                                self.set_toast("Clipboard is empty.");
                            } else {
                                self.base_url_input = trimmed;
                                self.trigger_reconnect();
                            }
                        }
                        Err(err) => self.set_toast(format!("Clipboard unavailable: {err}")),
                    }
                }

                UiAction::SelectModel(model) => {
                    self.active_model = model.clone();
                    let _ = self
                        .db
                        .update_thread_model_override(&self.active_thread.id, Some(&model));
                    self.active_thread.model_override = Some(model.clone());
                    self.capability_notices.clear();
                    self.trigger_show(model);
                    self.recompute_budget();
                }

                UiAction::RefreshShow => {
                    let m = self.active_model.clone();
                    self.trigger_show(m);
                }

                UiAction::RefreshPs => self.trigger_ps(),

                UiAction::SetSafetyMode(mode) => {
                    self.active_profile.safety_mode = mode;
                    if let Ok(saved) = self.db.update_profile(&self.active_profile) {
                        self.active_profile = saved;
                        self.profiles = self.db.list_profiles().unwrap_or_default();
                    }
                    self.safety_policy = SafetyPolicyConfig::default();
                    self.circuit_breaker_reason = None;
                }

                UiAction::SetCwd(path) => {
                    if path.is_dir() {
                        self.cwd = path;
                        self.cwd_input = self.cwd.to_string_lossy().into_owned();
                        self.refresh_device_context();
                        self.recompute_budget();
                        self.set_toast(format!("CWD set to {}", self.cwd.display()));
                    } else {
                        self.cwd_input = self.cwd.to_string_lossy().into_owned();
                        self.set_toast(format!("Directory does not exist: {}", path.display()));
                    }
                }

                UiAction::PickCwdFolder => {
                    let tx = self.async_tx.clone();
                    let ctx = self.egui_ctx.clone();
                    let start_dir = self.cwd.clone();
                    self.runtime.spawn(async move {
                        let picked = AssertUnwindSafe(async move {
                            rfd::AsyncFileDialog::new()
                                .set_directory(&start_dir)
                                .pick_folder()
                                .await
                                .map(|h| h.path().to_path_buf())
                        })
                        .catch_unwind()
                        .await
                        .map_err(|_| "desktop portal unavailable".to_string());
                        let _ = tx.send(UiAsyncEvent::FolderPicked(picked));
                        ctx.request_repaint();
                    });
                }

                UiAction::ToggleTheme => {
                    self.theme_mode = self.theme_mode.toggle();
                    theme::apply_theme(&self.egui_ctx, self.theme_mode);
                }

                UiAction::NewThread => {
                    let count = self.threads.len() + 1;
                    match self
                        .db
                        .create_thread(&self.active_profile.id, format!("Thread {count}"), None)
                    {
                        Ok(t) => {
                            self.threads.insert(0, t.clone());
                            self.active_thread = t;
                            self.messages.clear();
                            self.attachments_by_msg.clear();
                            self.capability_notices.clear();
                            self.circuit_breaker_reason = None;
                            self.blocked_notice = None;
                            self.turn_error = None;
                            self.recompute_budget();
                        }
                        Err(err) => self.set_toast(format!("Failed to create thread: {err:#}")),
                    }
                }

                UiAction::SelectThread(thread_id) => {
                    if let Some(t) = self.threads.iter().find(|t| t.id == thread_id).cloned() {
                        self.active_thread = t;
                        if let Some(override_m) = &self.active_thread.model_override {
                            if !override_m.trim().is_empty() {
                                self.active_model = override_m.clone();
                            }
                        }
                        self.messages = self.db.list_messages(&thread_id).unwrap_or_default();
                        self.reload_attachments_for_current_messages();
                        self.capability_notices.clear();
                        self.circuit_breaker_reason = None;
                        self.blocked_notice = None;
                        self.turn_error = None;
                        self.recompute_budget();
                    }
                }

                UiAction::RenameThread(thread_id, new_title) => {
                    if self.db.update_thread_title(&thread_id, &new_title).is_ok() {
                        self.threads = self
                            .db
                            .list_threads_for_profile(&self.active_profile.id)
                            .unwrap_or_default();
                        if self.active_thread.id == thread_id {
                            self.active_thread.title = new_title;
                        }
                    }
                }

                UiAction::DeleteThread(thread_id) => {
                    if self.threads.len() <= 1 {
                        self.set_toast("Cannot delete the last thread.");
                        continue;
                    }
                    if self.db.delete_thread(&thread_id).is_ok() {
                        let _ = self.db.gc_unreferenced_blobs();
                        self.threads = self
                            .db
                            .list_threads_for_profile(&self.active_profile.id)
                            .unwrap_or_default();
                        if self.active_thread.id == thread_id {
                            if let Some(next) = self.threads.first().cloned() {
                                self.active_thread = next;
                                self.messages =
                                    self.db.list_messages(&self.active_thread.id).unwrap_or_default();
                                self.reload_attachments_for_current_messages();
                                self.recompute_budget();
                            }
                        }
                    }
                }

                UiAction::ToggleKnowledgeEnabled(id, enabled) => {
                    if self.db.set_knowledge_enabled(&id, enabled).is_ok() {
                        self.reload_knowledge();
                        self.recompute_budget();
                    }
                }

                UiAction::SaveKnowledgeEntry => {
                    let title = self.knowledge_editor.title.trim().to_string();
                    let slug = self.knowledge_editor.slug.trim().to_string();
                    let content = self.knowledge_editor.content.clone();
                    if title.is_empty() || slug.is_empty() || content.trim().is_empty() {
                        self.knowledge_editor.error =
                            Some("Title, slug, and content are required.".into());
                        continue;
                    }
                    let profile_id = if self.knowledge_editor.scope == KnowledgeScope::Profile {
                        Some(self.active_profile.id.clone())
                    } else {
                        None
                    };

                    let res = if let Some(edit_id) = self.knowledge_editor.editing_id.clone() {
                        self.db
                            .update_knowledge_entry(UpdateKnowledgeEntry {
                                id: edit_id,
                                title,
                                slug,
                                scope: self.knowledge_editor.scope,
                                profile_id,
                                mode: self.knowledge_editor.mode,
                                tags: self.knowledge_editor.tags.clone(),
                                content,
                                enabled: self.knowledge_editor.enabled,
                            })
                            .map(|_| ())
                    } else {
                        self.db
                            .create_knowledge_entry(NewKnowledgeEntry {
                                title,
                                slug,
                                scope: self.knowledge_editor.scope,
                                profile_id,
                                mode: self.knowledge_editor.mode,
                                tags: self.knowledge_editor.tags.clone(),
                                content,
                                enabled: self.knowledge_editor.enabled,
                            })
                            .map(|_| ())
                    };

                    match res {
                        Ok(()) => {
                            self.knowledge_editor = KnowledgeEditorDraft::default();
                            self.reload_knowledge();
                            self.recompute_budget();
                            self.set_toast("Saved knowledge entry.");
                        }
                        Err(err) => {
                            self.knowledge_editor.error = Some(format!("{err:#}"));
                        }
                    }
                }

                UiAction::DeleteKnowledgeEntry(id) => {
                    if self.db.delete_knowledge_entry(&id).is_ok() {
                        if self.knowledge_editor.editing_id.as_deref() == Some(&id) {
                            self.knowledge_editor = KnowledgeEditorDraft::default();
                        }
                        self.reload_knowledge();
                        self.recompute_budget();
                    }
                }

                UiAction::SearchKnowledgeFts(query) => {
                    let db = self.db.clone();
                    let pid = self.active_profile.id.clone();
                    let tx = self.async_tx.clone();
                    let ctx = self.egui_ctx.clone();
                    self.runtime.spawn(async move {
                        let res = db
                            .search_knowledge_async(query, pid, KnowledgeScope::current_os(), 10)
                            .await
                            .map_err(|e| format!("{e:#}"));
                        let _ = tx.send(UiAsyncEvent::KnowledgeFtsResults(res));
                        ctx.request_repaint();
                    });
                }

                UiAction::SendMessage => {
                    let text = self.composer_text.trim().to_string();
                    if text.is_empty() && self.pending_images.is_empty() {
                        continue;
                    }
                    self.composer_text.clear();
                    self.at_picker_open = false;
                    self.last_user_prompt = Some(text.clone());
                    self.start_agent_turn(text);
                }

                UiAction::RetryLastTurn => {
                    let resume_from_history = self.messages.iter().any(|m| {
                        m.seq > self.active_thread.compacted_until_seq
                            && matches!(m.role, MessageRole::User | MessageRole::Tool)
                    });
                    let prompt = if resume_from_history {
                        self.messages
                            .iter()
                            .rev()
                            .find(|m| m.role == MessageRole::User)
                            .map(|m| m.content.clone())
                            .or_else(|| self.last_user_prompt.clone())
                            .unwrap_or_default()
                    } else {
                        self.last_user_prompt.clone().unwrap_or_default()
                    };
                    if !prompt.is_empty() || resume_from_history {
                        self.turn_error = None;
                        self.start_agent_turn_with_mode(prompt, resume_from_history);
                    }
                }

                UiAction::CompactThreadMemory => {
                    self.start_manual_compaction();
                }

                UiAction::ToggleToolsEnabled(enabled) => {
                    self.tools_enabled = enabled;
                    self.recompute_budget();
                }

                UiAction::SetThinkChoice(choice) => {
                    self.settings_draft.think_choice = choice;
                    let mut settings = self.active_client_settings();
                    settings.think = choice.to_opt();
                    self.active_profile.ollama_options_json =
                        serde_json::to_string(&settings).unwrap_or_else(|_| "{}".into());
                    if let Ok(saved) = self.db.update_profile(&self.active_profile) {
                        self.active_profile = saved;
                        self.profiles = self
                            .db
                            .list_profiles()
                            .unwrap_or_else(|_| vec![self.active_profile.clone()]);
                    }
                    self.set_toast(format!("Think mode set to '{}'.", choice.label()));
                }

                UiAction::ToggleEnterToSend(enabled) => {
                    self.enter_to_send = enabled;
                }

                UiAction::CancelTurn => {
                    if let Some(cancel) = &self.active_cancel {
                        cancel.cancel();
                    }
                    if let Some(mut approval) = self.pending_approval.take() {
                        if let Some(tx) = approval.responder.take() {
                            let _ = tx.send(ApprovalResponse::Reject("Cancelled by user".into()));
                        }
                    }
                }

                UiAction::RespondApproval(resp) => {
                    if let Some(mut approval) = self.pending_approval.take() {
                        if let Some(tx) = approval.responder.take() {
                            let _ = tx.send(resp);
                        }
                    }
                }

                UiAction::ContinueTurbo => {
                    self.circuit_breaker_reason = None;
                    self.safety_policy.max_turbo_steps =
                        self.safety_policy.max_turbo_steps.saturating_add(10);
                    self.start_agent_turn(
                        "Continue executing the next steps of the task.".to_string(),
                    );
                }

                UiAction::SwitchToReviewFromBreaker => {
                    self.circuit_breaker_reason = None;
                    self.active_profile.safety_mode = SafetyMode::Review;
                    let _ = self.db.update_profile(&self.active_profile);
                    self.safety_policy = SafetyPolicyConfig::default();
                    self.set_toast("Switched safety mode to Review.");
                }

                UiAction::RunInInteractiveTerminal(cmd) => {
                    self.dispatch_command_to_pty(&cmd);
                }

                UiAction::PickVisionImage => {
                    if !self.active_show().is_some_and(|s| s.supports_vision()) {
                        self.set_toast("Active model lacks 'vision' capability.");
                        continue;
                    }
                    let tx = self.async_tx.clone();
                    let ctx = self.egui_ctx.clone();
                    let start_dir = self.cwd.clone();
                    self.runtime.spawn(async move {
                        let picked = AssertUnwindSafe(async move {
                            rfd::AsyncFileDialog::new()
                                .set_directory(&start_dir)
                                .add_filter("Images", &["png", "jpg", "jpeg", "webp"])
                                .pick_file()
                                .await
                                .map(|h| h.path().to_path_buf())
                        })
                        .catch_unwind()
                        .await
                        .map_err(|_| "desktop portal unavailable".to_string());
                        let _ = tx.send(UiAsyncEvent::ImageFilePicked(picked));
                        ctx.request_repaint();
                    });
                }

                UiAction::AddVisionImagePath(path) => {
                    if !self.active_show().is_some_and(|s| s.supports_vision()) {
                        self.set_toast("Active model lacks 'vision' capability.");
                        continue;
                    }
                    self.spawn_process_image(path);
                }

                UiAction::RemovePendingImage(idx) => {
                    if idx < self.pending_images.len() {
                        self.pending_images.remove(idx);
                    }
                }

                UiAction::RestartPty => {
                    let repaint_ctx = self.egui_ctx.clone();
                    let repaint_cb: RepaintCallback = Arc::new(move || {
                        repaint_ctx.request_repaint();
                    });
                    let cfg = PtyConfig {
                        rows: self.terminal_state.last_grid_size.map_or(PTY_DEFAULT_ROWS, |(r, _)| r),
                        cols: self.terminal_state.last_grid_size.map_or(PTY_DEFAULT_COLS, |(_, c)| c),
                        cwd: self.cwd.clone(),
                        shell: None,
                        tail_capacity: crate::config::PTY_RING_BUFFER_LINES,
                        dynamic_secrets: self.active_profile.dynamic_secrets(),
                    };
                    // Drop old PTY first so ConPTY closes cleanly before spawning replacement.
                    self.pty = None;
                    match InteractivePty::spawn(cfg, Some(repaint_cb)) {
                        Ok(new_pty) => {
                            self.pty = Some(new_pty);
                            self.pty_error = None;
                            self.terminal_state.request_focus = true;
                            self.set_toast("Restarted interactive PTY shell.");
                        }
                        Err(err) => {
                            let msg = format!("Failed to restart PTY: {err:#}");
                            self.pty_error = Some(msg.clone());
                            self.set_toast(msg);
                        }
                    }
                }

                UiAction::SendTerminalTailToChat(n) => {
                    if let Some(pty) = &self.pty {
                        let secrets = self.active_profile.dynamic_secrets();
                        let refs: Vec<&str> = secrets.iter().map(String::as_str).collect();
                        let tail = pty.tail_lines_with_secrets(n, &refs);
                        if tail.trim().is_empty() {
                            self.set_toast("Terminal buffer is empty.");
                        } else {
                            append_terminal_snippet(&mut self.composer_text, &tail);
                            self.recompute_budget();
                            self.set_toast(format!("Inserted last {n} scrubbed lines into chat."));
                        }
                    }
                }

                UiAction::SendTerminalSelectionToChat(raw) => {
                    let secrets = self.active_profile.dynamic_secrets();
                    let refs: Vec<&str> = secrets.iter().map(String::as_str).collect();
                    let scrubbed = redaction::scrub_with_secrets(&raw, &refs);
                    if !scrubbed.trim().is_empty() {
                        append_terminal_snippet(&mut self.composer_text, &scrubbed);
                        self.recompute_budget();
                        self.set_toast("Inserted scrubbed terminal selection into chat.");
                    }
                }

                UiAction::CopyToClipboard(text) => {
                    match arboard::Clipboard::new().and_then(|mut cb| cb.set_text(text)) {
                        Ok(()) => self.set_toast("Copied selection to clipboard."),
                        Err(err) => self.set_toast(format!("Clipboard copy unavailable: {err}")),
                    }
                }

                UiAction::PasteFromClipboardToPty => {
                    match arboard::Clipboard::new().and_then(|mut cb| cb.get_text()) {
                        Ok(text) => {
                            if let Some(pty) = &self.pty {
                                if pty.status() == PtyStatus::Running && !text.is_empty() {
                                    let bracketed_paste = {
                                        let mut term = pty.term().lock();
                                        let bracketed = term
                                            .mode()
                                            .contains(alacritty_terminal::term::TermMode::BRACKETED_PASTE);
                                        term.scroll_display(alacritty_terminal::grid::Scroll::Bottom);
                                        bracketed
                                    };
                                    let payload: Vec<u8> = if bracketed_paste {
                                        let mut buf = Vec::with_capacity(text.len() + 12);
                                        buf.extend_from_slice(b"\x1b[200~");
                                        buf.extend_from_slice(text.as_bytes());
                                        buf.extend_from_slice(b"\x1b[201~");
                                        buf
                                    } else {
                                        text.into_bytes()
                                    };
                                    if let Err(err) = pty.write_input(&payload) {
                                        self.set_toast(format!("PTY paste failed: {err:#}"));
                                    }
                                }
                            }
                        }
                        Err(err) => self.set_toast(format!("Clipboard paste unavailable: {err}")),
                    }
                }

                UiAction::RefreshDeviceContext => {
                    self.refresh_device_context();
                    self.recompute_budget();
                }

                UiAction::SaveDeviceSlices => {
                    self.active_profile.device_slices_json =
                        serde_json::to_string(&self.device_slices).unwrap_or_else(|_| "{}".into());
                    match self.db.update_profile(&self.active_profile) {
                        Ok(saved) => {
                            self.active_profile = saved;
                            self.refresh_device_context();
                            self.recompute_budget();
                            self.set_toast("Saved device context slices.");
                        }
                        Err(err) => self.set_toast(format!("Failed to save slices: {err:#}")),
                    }
                }

                UiAction::RefreshCommandLogs => {
                    self.reload_command_logs();
                }

                UiAction::RefreshJobs => {
                    self.bg_jobs = self.job_manager.list(40);
                }

                UiAction::StopBackgroundJob(job_id) => {
                    match self.job_manager.stop(&job_id) {
                        Ok(_) => {
                            self.bg_jobs = self.job_manager.list(40);
                            self.set_toast(format!("Stopped background job '{job_id}'."));
                        }
                        Err(err) => self.set_toast(format!("Failed to stop {job_id}: {err:#}")),
                    }
                }

                UiAction::SendJobTailToChat(job_id) => {
                    match self.job_manager.status(&job_id, 60) {
                        Ok(snap) => {
                            let secrets = self.active_profile.dynamic_secrets();
                            let refs: Vec<&str> = secrets.iter().map(String::as_str).collect();
                            let clean = redaction::scrub_with_secrets(&snap.format_summary(), &refs);
                            append_terminal_snippet(&mut self.composer_text, &clean);
                            self.recompute_budget();
                            self.set_toast(format!("Inserted {job_id} tail into chat."));
                        }
                        Err(err) => self.set_toast(format!("Job {job_id} unavailable: {err:#}")),
                    }
                }

                UiAction::Toast(msg) => {
                    self.set_toast(msg);
                }
            }
        }
    }

    fn spawn_process_image(&self, path: PathBuf) {
        let original_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("image")
            .to_string();
        let tx = self.async_tx.clone();
        let ctx = self.egui_ctx.clone();
        self.runtime.spawn_blocking(move || {
            let result = process_image_file(&path, None).map_err(|e| format!("{e:#}"));
            let _ = tx.send(UiAsyncEvent::ImageProcessed {
                original_name,
                result,
            });
            ctx.request_repaint();
        });
    }

    fn dispatch_command_to_pty(&mut self, cmd: &str) {
        let secrets = self.active_profile.dynamic_secrets();
        let refs: Vec<&str> = secrets.iter().map(String::as_str).collect();
        let class = classify_command(cmd, &self.cwd);
        if let Some(cat) = class.catastrophic {
            let _ = self.db.append_command_log(
                NewCommandLog {
                    thread_id: Some(self.active_thread.id.clone()),
                    message_id: None,
                    channel: CommandChannel::InteractivePtyBridge,
                    safety_mode: self.active_profile.safety_mode,
                    decision: CommandDecision::BlockedCatastrophic,
                    command: cmd.to_string(),
                    cwd: self.cwd.to_string_lossy().into_owned(),
                    exit_code: None,
                    timed_out: false,
                    duration_ms: 0,
                    stdout_excerpt: String::new(),
                    stderr_excerpt: cat.reason.clone(),
                },
                &refs,
            );
            self.blocked_notice = Some(cat.reason);
            self.reload_command_logs();
            return;
        }

        let Some(pty) = &self.pty else {
            self.set_toast("Interactive PTY is not running.");
            return;
        };

        match pty.send_command_line(cmd) {
            Ok(()) => {
                self.show_terminal = true;
                self.terminal_state.request_focus = true;
                let _ = self.db.append_command_log(
                    NewCommandLog {
                        thread_id: Some(self.active_thread.id.clone()),
                        message_id: None,
                        channel: CommandChannel::InteractivePtyBridge,
                        safety_mode: self.active_profile.safety_mode,
                        decision: CommandDecision::UserApproved,
                        command: cmd.to_string(),
                        cwd: self.cwd.to_string_lossy().into_owned(),
                        exit_code: None,
                        timed_out: false,
                        duration_ms: 0,
                        stdout_excerpt: String::new(),
                        stderr_excerpt: String::new(),
                    },
                    &refs,
                );
                self.reload_command_logs();
                self.set_toast("Dispatched command to Interactive Terminal.");
            }
            Err(err) => {
                self.set_toast(format!("Failed to send command to PTY: {err:#}"));
            }
        }
    }

    fn start_agent_turn(&mut self, user_text: String) {
        self.start_agent_turn_with_mode(user_text, false);
    }

    fn start_agent_turn_with_mode(&mut self, user_text: String, resume_from_history: bool) {
        if self.active_cancel.is_some() {
            self.set_toast("An agent turn is already running.");
            return;
        }
        let Some(client) = self.client.clone() else {
            self.set_toast("Ollama client is not configured. Check base_url.");
            return;
        };
        if self.active_model.trim().is_empty() {
            self.set_toast("Select a model before sending a message.");
            return;
        }

        self.capability_notices.clear();
        self.circuit_breaker_reason = None;
        self.blocked_notice = None;
        self.turn_error = None;

        // Auto-title first thread message if still generic
        if self.messages.is_empty() && !user_text.trim().is_empty() {
            let short_title: String = user_text
                .lines()
                .next()
                .unwrap_or("Chat")
                .chars()
                .take(42)
                .collect();
            if !short_title.trim().is_empty()
                && (self.active_thread.title == "New Chat"
                    || self.active_thread.title.starts_with("Thread "))
            {
                let _ = self
                    .db
                    .update_thread_title(&self.active_thread.id, short_title.trim());
                self.active_thread.title = short_title.trim().to_string();
                self.threads = self
                    .db
                    .list_threads_for_profile(&self.active_profile.id)
                    .unwrap_or_default();
            }
        }

        let taken_images: Vec<(String, ProcessedImage)> = self
            .pending_images
            .drain(..)
            .map(|p| (p.original_name, p.processed))
            .collect();
        let user_images: Vec<String> = taken_images
            .iter()
            .map(|(_, img)| img.base64.clone())
            .collect();

        let pty_bridge: Option<PtyBridgeCallback> = if self
            .pty
            .as_ref()
            .is_some_and(|p| p.status() == PtyStatus::Running)
        {
            let bridge_tx = self.pty_bridge_tx.clone();
            let bridge_ctx = self.egui_ctx.clone();
            let cb: PtyBridgeCallback = Arc::new(move |cmd: &str| {
                bridge_tx
                    .send(cmd.to_string())
                    .map_err(|_| anyhow::anyhow!("UI PTY bridge receiver closed"))?;
                bridge_ctx.request_repaint();
                Ok(())
            });
            Some(cb)
        } else {
            None
        };

        let repaint_ctx = self.egui_ctx.clone();
        let repaint_cb: RepaintCallback = Arc::new(move || {
            repaint_ctx.request_repaint();
        });

        let mut cfg = AgentTurnConfig::new(
            self.active_profile.clone(),
            self.active_thread.id.clone(),
            self.active_model.clone(),
            self.cwd.clone(),
            user_text,
        );
        cfg.show = self.active_show().cloned();
        cfg.settings = self.active_client_settings();
        cfg.safety_policy = self.safety_policy.clone();
        cfg.device_slices = self.device_slices;
        cfg.user_images = user_images;
        cfg.resume_from_history = resume_from_history;
        cfg.tools_enabled = self.tools_enabled;
        cfg.pty_bridge = pty_bridge;
        cfg.repaint_cb = Some(repaint_cb);

        let cancel = CancellationToken::new();
        let (agent_tx, agent_rx) = mpsc::unbounded_channel();
        self.active_cancel = Some(cancel.clone());
        self.agent_rx = Some(agent_rx);
        self.streaming = Some(StreamingTurnState::default());
        self.goal_progress = None;

        let runner = AgentRunner::with_jobs(self.db.clone(), client, self.job_manager.clone());
        let async_tx = self.async_tx.clone();
        let ctx = self.egui_ctx.clone();

        self.runtime.spawn(async move {
            let outcome = runner
                .run_turn(cfg, agent_tx, cancel)
                .await
                .map_err(|e| format!("{e:#}"));
            let _ = async_tx.send(UiAsyncEvent::TurnFinished {
                outcome,
                pending_images: taken_images,
            });
            ctx.request_repaint();
        });
    }

    fn start_manual_compaction(&mut self) {
        if self.active_cancel.is_some() || self.is_compacting {
            self.set_toast("An agent operation is already running.");
            return;
        }
        let Some(client) = self.client.clone() else {
            self.set_toast("Ollama client is not configured. Check base_url.");
            return;
        };
        if self.active_model.trim().is_empty() {
            self.set_toast("Select a model before compacting memory.");
            return;
        }
        if !self
            .messages
            .iter()
            .any(|m| m.seq > self.active_thread.compacted_until_seq)
        {
            self.set_toast("No uncompacted messages to compact.");
            return;
        }

        self.turn_error = None;
        self.is_compacting = true;
        let cancel = CancellationToken::new();
        self.active_cancel = Some(cancel.clone());

        let repaint_ctx = self.egui_ctx.clone();
        let repaint_cb: RepaintCallback = Arc::new(move || {
            repaint_ctx.request_repaint();
        });
        let cfg = AgentCompactionConfig {
            profile: self.active_profile.clone(),
            thread_id: self.active_thread.id.clone(),
            model: self.active_model.clone(),
            show: self.active_show().cloned(),
            settings: self.active_client_settings(),
            keep_recent_user_turns: 1,
            repaint_cb: Some(repaint_cb),
        };

        let runner = AgentRunner::new(self.db.clone(), client);
        let async_tx = self.async_tx.clone();
        let ctx = self.egui_ctx.clone();
        self.runtime.spawn(async move {
            let res = runner
                .compact_thread(&cfg, cancel)
                .await
                .map_err(|e| format!("{e:#}"));
            let _ = async_tx.send(UiAsyncEvent::CompactionFinished(res));
            ctx.request_repaint();
        });
    }
}

impl eframe::App for OllamaTermApp {
    fn update(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        if !self.gl_logged {
            self.gl_logged = true;
            if let Some(gl) = frame.gl() {
                // SAFETY: `frame.gl()` provides a valid active OpenGL context for querying string metadata.
                let renderer = unsafe { gl.get_parameter_string(glow::RENDERER) };
                let version = unsafe { gl.get_parameter_string(glow::VERSION) };
                info!(%renderer, %version, "initialized glow OpenGL context");
            } else {
                warn!("eframe started without active glow context reference");
            }
        }

        self.frame_count += 1;

        self.poll_agent_events();
        self.poll_async_events();

        while let Ok(cmd) = self.pty_bridge_rx.try_recv() {
            if let Some(pty) = &self.pty {
                if let Err(err) = pty.send_command_line(&cmd) {
                    self.set_toast(format!("PTY bridge dispatch failed: {err:#}"));
                } else {
                    self.show_terminal = true;
                    self.terminal_state.request_focus = true;
                }
            }
        }

        if let Some(toast) = &self.toast {
            if Instant::now() >= toast.expires_at {
                self.toast = None;
            }
        }

        let theme = AppTheme::from_mode(self.theme_mode);
        let mut actions: Vec<UiAction> = Vec::new();
        let is_agent_running = self.active_cancel.is_some();
        let remote_cpu_only = is_remote_cpu_only(self.ps.as_ref(), &self.active_model);
        let running_jobs_count = self
            .bg_jobs
            .iter()
            .filter(|j| j.status == JobStatus::Running)
            .count();
        if (running_jobs_count > 0 || self.show_jobs)
            && self.last_jobs_refresh.elapsed() >= Duration::from_millis(500)
        {
            self.bg_jobs = self.job_manager.list(40);
            self.last_jobs_refresh = Instant::now();
        }
        if is_agent_running || running_jobs_count > 0 {
            ctx.request_repaint_after(Duration::from_millis(250));
        }

        // Top Bar
        egui::TopBottomPanel::top("top_bar_panel")
            .frame(
                egui::Frame::new()
                    .fill(theme.bg_panel)
                    .inner_margin(egui::Margin::symmetric(10, 8)),
            )
            .show(ctx, |ui| {
                let show_ref = self.show_cache.get(&self.active_model);
                top_bar::render(
                    ui,
                    top_bar::TopBarView {
                        theme: &theme,
                        theme_mode: self.theme_mode,
                        profiles: &self.profiles,
                        active_profile_id: &self.active_profile.id,
                        new_profile_draft: &mut self.new_profile_draft,
                        base_url_input: &mut self.base_url_input,
                        connection_status: &self.connection_status,
                        tags: &self.tags,
                        active_model: &self.active_model,
                        show: show_ref,
                        show_loading: self.show_loading,
                        ps_loading: self.ps_loading,
                        remote_cpu_only,
                        can_compact: !is_agent_running
                            && !self.is_compacting
                            && !self.active_model.trim().is_empty()
                            && self
                                .messages
                                .iter()
                                .any(|m| m.seq > self.active_thread.compacted_until_seq),
                        is_compacting: self.is_compacting,
                        safety_mode: self.active_profile.safety_mode,
                        cwd_input: &mut self.cwd_input,
                        budget: &self.live_budget,
                        show_settings: &mut self.show_settings,
                        show_device: &mut self.show_device,
                        show_rules: &mut self.show_rules,
                        show_logs: &mut self.show_logs,
                        show_jobs: &mut self.show_jobs,
                        running_jobs_count,
                        show_terminal: &mut self.show_terminal,
                    },
                    &mut actions,
                );
            });

        // Bottom Status Toast Bar (when toast is active)
        if let Some(toast) = &self.toast {
            egui::TopBottomPanel::bottom("toast_bar_panel")
                .frame(
                    egui::Frame::new()
                        .fill(theme.bg_card_alt)
                        .inner_margin(egui::Margin::symmetric(10, 4)),
                )
                .show(ctx, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(&toast.message).small().color(theme.accent));
                    });
                });
        }

        // Left Sidebar (Threads + Always-On Rules)
        egui::SidePanel::left("sidebar_panel")
            .resizable(true)
            .default_width(240.0)
            .min_width(180.0)
            .max_width(360.0)
            .frame(
                egui::Frame::new()
                    .fill(theme.bg_panel)
                    .inner_margin(egui::Margin::same(8)),
            )
            .show(ctx, |ui| {
                sidebar::render(
                    ui,
                    sidebar::SidebarView {
                        theme: &theme,
                        threads: &self.threads,
                        active_thread_id: &self.active_thread.id,
                        renaming_thread_id: &mut self.renaming_thread_id,
                        rename_thread_draft: &mut self.rename_thread_draft,
                        always_on_entries: &self.always_on_entries,
                        always_on_total_tokens: self.always_on_total_tokens,
                        is_agent_running,
                    },
                    &mut actions,
                );
            });

        // Right Panel: Interactive PTY Terminal
        if self.show_terminal {
            let shell_label = self.device_context.shell.clone();
            egui::SidePanel::right("terminal_side_panel")
                .resizable(true)
                .default_width(480.0)
                .min_width(280.0)
                .frame(
                    egui::Frame::new()
                        .fill(theme.bg_panel)
                        .inner_margin(egui::Margin::same(8)),
                )
                .show(ctx, |ui| {
                    terminal_pane::render(
                        ui,
                        terminal_pane::TerminalPaneView {
                            theme: &theme,
                            pty: self.pty.as_ref(),
                            pty_error: self.pty_error.as_deref(),
                            shell_label: &shell_label,
                            state: &mut self.terminal_state,
                        },
                        &mut actions,
                    );
                });
        }

        // Central Panel: Chat Workspace
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(theme.bg_canvas)
                    .inner_margin(egui::Margin::same(10)),
            )
            .show(ctx, |ui| {
                let device_summary = format!(
                    "{} ({}) | {} | cwd: {}",
                    self.device_context.distro,
                    self.device_context.arch,
                    self.device_context.shell,
                    self.cwd.display()
                );
                let scoped_knowledge = self.scoped_knowledge_entries();
                let show_ref = self.show_cache.get(&self.active_model);
                let prev_composer_len = self.composer_text.len();

                chat_pane::render(
                    ui,
                    chat_pane::ChatPaneView {
                        theme: &theme,
                        active_model: &self.active_model,
                        show: show_ref,
                        remote_cpu_only,
                        active_thread: &self.active_thread,
                        budget: &self.live_budget,
                        is_compacting: self.is_compacting,
                        device_summary: &device_summary,
                        messages: &self.messages,
                        attachments_by_msg: &self.attachments_by_msg,
                        thumbnail_textures: &self.thumbnail_textures,
                        streaming: self.streaming.as_ref(),
                        goal_progress: self.goal_progress.as_ref(),
                        pending_approval: &mut self.pending_approval,
                        circuit_breaker_reason: &mut self.circuit_breaker_reason,
                        blocked_notice: &mut self.blocked_notice,
                        turn_error: &mut self.turn_error,
                        capability_notices: &self.capability_notices,
                        composer_text: &mut self.composer_text,
                        manual_image_path: &mut self.manual_image_path,
                        show_manual_image_input: &mut self.show_manual_image_input,
                        pending_images: &self.pending_images,
                        scoped_knowledge: &scoped_knowledge,
                        at_picker_open: &mut self.at_picker_open,
                        think_choice: self.settings_draft.think_choice,
                        tools_enabled: &mut self.tools_enabled,
                        enter_to_send: &mut self.enter_to_send,
                        can_retry: self.last_user_prompt.is_some()
                            || self
                                .messages
                                .iter()
                                .any(|m| m.seq > self.active_thread.compacted_until_seq),
                        is_agent_running,
                    },
                    &mut actions,
                );

                if self.composer_text.len() != prev_composer_len {
                    self.recompute_budget();
                }
            });

        // Drawers / Windows
        let show_ref = self.show_cache.get(&self.active_model).cloned();
        drawers::render_settings_drawer(
            ctx,
            &mut self.show_settings,
            &theme,
            &mut self.settings_draft,
            &self.tags,
            show_ref.as_ref(),
            self.ps.as_ref(),
            &mut actions,
        );
        drawers::render_device_drawer(
            ctx,
            &mut self.show_device,
            &theme,
            &mut self.device_slices,
            &self.device_context,
            &self.device_preview,
            &mut actions,
        );
        drawers::render_knowledge_drawer(
            ctx,
            &mut self.show_rules,
            &theme,
            &self.all_knowledge,
            &mut self.knowledge_editor,
            &mut self.knowledge_fts_query,
            &self.knowledge_fts_results,
            &mut actions,
        );
        drawers::render_logs_drawer(
            ctx,
            &mut self.show_logs,
            &theme,
            &self.command_logs,
            &mut self.log_filter_channel,
            &mut self.log_filter_decision,
            &mut self.log_filter_search,
            &mut actions,
        );
        drawers::render_jobs_drawer(
            ctx,
            &mut self.show_jobs,
            &theme,
            &self.bg_jobs,
            &mut actions,
        );

        self.handle_actions(actions);

        // Headless smoke test clean 3-frame exit
        if self.smoke_headless {
            if self.frame_count >= 3 {
                if !self.close_sent {
                    self.close_sent = true;
                    info!(
                        frames = self.frame_count,
                        data_dir = %self.paths.data_dir.display(),
                        app = APP_DISPLAY_NAME,
                        "smoke-headless completed; closing viewport cleanly"
                    );
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
            } else {
                ctx.request_repaint();
            }
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        if let Some(cancel) = self.active_cancel.take() {
            cancel.cancel();
        }
        if let Some(mut approval) = self.pending_approval.take() {
            if let Some(tx) = approval.responder.take() {
                let _ = tx.send(ApprovalResponse::Reject("Application exiting".into()));
            }
        }
        self.job_manager.stop_all();
        self.pty.take();
        info!("OllamaTermApp clean exit teardown complete");
    }
}

fn is_remote_cpu_only(ps: Option<&PsResponse>, active_model: &str) -> bool {
    let Some(ps) = ps else {
        return false;
    };
    let trimmed = active_model.trim();
    if trimmed.is_empty() {
        return false;
    }
    ps.models.iter().any(|m| {
        (m.name == trimmed || m.model.as_deref() == Some(trimmed))
            && m.size.unwrap_or(0) > 0
            && m.size_vram == Some(0)
    })
}

fn decode_texture(ctx: &egui::Context, name: &str, bytes: &[u8]) -> Option<TextureHandle> {
    let dyn_img = image::load_from_memory(bytes).ok()?;
    let rgba = dyn_img.to_rgba8();
    let size = [rgba.width() as usize, rgba.height() as usize];
    let color_img = ColorImage::from_rgba_unmultiplied(size, rgba.as_raw());
    Some(ctx.load_texture(name, color_img, TextureOptions::LINEAR))
}

fn append_terminal_snippet(composer: &mut String, snippet: &str) {
    if !composer.is_empty() && !composer.ends_with('\n') {
        composer.push('\n');
    }
    composer.push_str("```terminal\n");
    composer.push_str(snippet.trim_end_matches('\n'));
    composer.push_str("\n```\n");
}
