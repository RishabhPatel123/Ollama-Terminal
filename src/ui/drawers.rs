use chrono::{DateTime, Local, TimeZone};
use egui::{RichText, ScrollArea, Stroke};

use crate::config::{DEFAULT_NUM_CTX, MAX_NUM_CTX_CAP, MIN_NUM_CTX};
use crate::device::{DeviceContext, DeviceSliceConfig};
use crate::exec::{JobSnapshot, JobStatus};
use crate::ollama::budget::NUM_CTX_PRESETS;
use crate::ollama::types::{OllamaClientSettings, OllamaOptions, PsResponse, ShowResponse, TagsResponse, ThinkValue};
use crate::storage::knowledge::estimate_tokens;
use crate::storage::models::{
    CommandChannel, CommandDecision, CommandLog, KnowledgeEntry, KnowledgeMode, KnowledgeScope,
    Profile,
};
use crate::ui::theme::{capability_badge, pill_badge, AppTheme};
use crate::ui::UiAction;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThinkChoice {
    ModelDefault,
    True,
    False,
    Low,
    Medium,
    High,
}

impl ThinkChoice {
    pub fn from_opt(v: Option<&ThinkValue>) -> Self {
        match v {
            None => Self::ModelDefault,
            Some(ThinkValue::Bool(true)) => Self::True,
            Some(ThinkValue::Bool(false)) => Self::False,
            Some(ThinkValue::Level(s)) => match s.to_ascii_lowercase().as_str() {
                "low" => Self::Low,
                "medium" => Self::Medium,
                "high" => Self::High,
                _ => Self::ModelDefault,
            },
        }
    }

    pub fn to_opt(self) -> Option<ThinkValue> {
        match self {
            Self::ModelDefault => None,
            Self::True => Some(ThinkValue::Bool(true)),
            Self::False => Some(ThinkValue::Bool(false)),
            Self::Low => Some(ThinkValue::Level("low".into())),
            Self::Medium => Some(ThinkValue::Level("medium".into())),
            Self::High => Some(ThinkValue::Level("high".into())),
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::ModelDefault => "Model Default",
            Self::True => "true",
            Self::False => "false",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

#[derive(Debug, Clone)]
pub struct SettingsDraft {
    pub profile_id: String,
    pub name: String,
    pub base_url: String,
    pub auth_bearer_token: String,
    pub show_bearer_token: bool,
    pub custom_headers_json: String,
    pub default_model: String,
    pub system_prompt: String,
    pub keep_alive: String,
    pub think_choice: ThinkChoice,
    pub stream: bool,
    pub num_ctx_text: String,
    pub num_predict_text: String,
    pub temperature_text: String,
    pub top_p_text: String,
    pub top_k_text: String,
    pub repeat_penalty_text: String,
    pub seed_text: String,
    pub stop_sequences_text: String,
    pub validation_error: Option<String>,
}

impl SettingsDraft {
    pub fn from_profile(profile: &Profile) -> Self {
        let settings = serde_json::from_str::<OllamaClientSettings>(&profile.ollama_options_json)
            .unwrap_or_default();
        Self {
            profile_id: profile.id.clone(),
            name: profile.name.clone(),
            base_url: profile.base_url.clone(),
            auth_bearer_token: profile.auth_bearer_token.clone().unwrap_or_default(),
            show_bearer_token: false,
            custom_headers_json: profile.custom_headers_json.clone(),
            default_model: profile.default_model.clone(),
            system_prompt: profile.system_prompt.clone(),
            keep_alive: settings.keep_alive.unwrap_or_default(),
            think_choice: ThinkChoice::from_opt(settings.think.as_ref()),
            stream: settings.stream,
            num_ctx_text: settings
                .options
                .num_ctx
                .unwrap_or(DEFAULT_NUM_CTX)
                .to_string(),
            num_predict_text: settings
                .options
                .num_predict
                .map(|v| v.to_string())
                .unwrap_or_default(),
            temperature_text: settings
                .options
                .temperature
                .map(|v| v.to_string())
                .unwrap_or_default(),
            top_p_text: settings
                .options
                .top_p
                .map(|v| v.to_string())
                .unwrap_or_default(),
            top_k_text: settings
                .options
                .top_k
                .map(|v| v.to_string())
                .unwrap_or_default(),
            repeat_penalty_text: settings
                .options
                .repeat_penalty
                .map(|v| v.to_string())
                .unwrap_or_default(),
            seed_text: settings
                .options
                .seed
                .map(|v| v.to_string())
                .unwrap_or_default(),
            stop_sequences_text: settings
                .options
                .stop
                .unwrap_or_default()
                .join("\n"),
            validation_error: None,
        }
    }

    pub fn build_client_settings(&self, show: Option<&ShowResponse>) -> Result<OllamaClientSettings, String> {
        let num_ctx = if self.num_ctx_text.trim().is_empty() {
            Some(DEFAULT_NUM_CTX)
        } else {
            let parsed = self
                .num_ctx_text
                .trim()
                .parse::<u32>()
                .map_err(|_| "num_ctx must be an integer".to_string())?;
            let upper = show
                .and_then(|s| s.serving_context_length)
                .unwrap_or(MAX_NUM_CTX_CAP)
                .max(MAX_NUM_CTX_CAP);
            Some(parsed.clamp(MIN_NUM_CTX, upper))
        };

        let num_predict = parse_opt::<i32>(&self.num_predict_text, "num_predict")?;
        let temperature = parse_opt::<f32>(&self.temperature_text, "temperature")?;
        let top_p = parse_opt::<f32>(&self.top_p_text, "top_p")?;
        let top_k = parse_opt::<u32>(&self.top_k_text, "top_k")?;
        let repeat_penalty = parse_opt::<f32>(&self.repeat_penalty_text, "repeat_penalty")?;
        let seed = parse_opt::<i64>(&self.seed_text, "seed")?;

        let stops: Vec<String> = self
            .stop_sequences_text
            .lines()
            .map(|l| l.trim_end_matches('\r').to_string())
            .filter(|l| !l.is_empty())
            .collect();

        let keep_alive = if self.keep_alive.trim().is_empty() {
            None
        } else {
            Some(self.keep_alive.trim().to_string())
        };

        Ok(OllamaClientSettings {
            keep_alive,
            think: self.think_choice.to_opt(),
            stream: self.stream,
            options: OllamaOptions {
                num_ctx,
                num_predict,
                temperature,
                top_p,
                top_k,
                repeat_penalty,
                seed,
                stop: if stops.is_empty() { None } else { Some(stops) },
            },
        }
        .normalized())
    }
}

fn parse_opt<T: std::str::FromStr>(raw: &str, name: &str) -> Result<Option<T>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        Ok(None)
    } else {
        trimmed
            .parse::<T>()
            .map(Some)
            .map_err(|_| format!("invalid {name} value: '{trimmed}'"))
    }
}

#[derive(Debug, Clone)]
pub struct KnowledgeEditorDraft {
    pub editing_id: Option<String>,
    pub title: String,
    pub slug: String,
    pub scope: KnowledgeScope,
    pub mode: KnowledgeMode,
    pub tags: String,
    pub content: String,
    pub enabled: bool,
    pub error: Option<String>,
}

impl Default for KnowledgeEditorDraft {
    fn default() -> Self {
        Self {
            editing_id: None,
            title: String::new(),
            slug: String::new(),
            scope: KnowledgeScope::Global,
            mode: KnowledgeMode::OnDemand,
            tags: String::new(),
            content: String::new(),
            enabled: true,
            error: None,
        }
    }
}

impl KnowledgeEditorDraft {
    pub fn from_entry(entry: &KnowledgeEntry) -> Self {
        Self {
            editing_id: Some(entry.id.clone()),
            title: entry.title.clone(),
            slug: entry.slug.clone(),
            scope: entry.scope,
            mode: entry.mode,
            tags: entry.tags.clone(),
            content: entry.content.clone(),
            enabled: entry.enabled,
            error: None,
        }
    }
}

pub(crate) fn render_settings_drawer(
    ctx: &egui::Context,
    open: &mut bool,
    theme: &AppTheme,
    draft: &mut SettingsDraft,
    tags: &TagsResponse,
    show: Option<&ShowResponse>,
    ps: Option<&PsResponse>,
    actions: &mut Vec<UiAction>,
) {
    if !*open {
        return;
    }

    egui::Window::new("Ollama Settings & Profile")
        .open(open)
        .default_width(560.0)
        .default_height(620.0)
        .resizable(true)
        .show(ctx, |ui| {
            ScrollArea::vertical()
                .id_salt("settings_drawer_scroll")
                .show(ui, |ui| {
                    ui.heading("Connection & Auth");
                    egui::Grid::new("settings_conn_grid")
                        .num_columns(2)
                        .spacing([10.0, 6.0])
                        .show(ui, |ui| {
                            ui.label("Profile Name:");
                            ui.add(egui::TextEdit::singleline(&mut draft.name).desired_width(340.0));
                            ui.end_row();

                            ui.label("base_url:");
                            ui.add(
                                egui::TextEdit::singleline(&mut draft.base_url)
                                    .desired_width(340.0)
                                    .hint_text("https://xxxx.trycloudflare.com"),
                            );
                            ui.end_row();

                            ui.label("Bearer Token:");
                            ui.horizontal(|ui| {
                                ui.add(
                                    egui::TextEdit::singleline(&mut draft.auth_bearer_token)
                                        .password(!draft.show_bearer_token)
                                        .desired_width(275.0)
                                        .hint_text("(optional, masked & scrubbed)"),
                                );
                                ui.checkbox(&mut draft.show_bearer_token, "Show");
                            });
                            ui.end_row();

                            ui.label("Custom Headers JSON:");
                            ui.add(
                                egui::TextEdit::multiline(&mut draft.custom_headers_json)
                                    .font(egui::TextStyle::Monospace)
                                    .desired_rows(2)
                                    .desired_width(340.0),
                            );
                            ui.end_row();

                            ui.label("Default Model:");
                            ui.horizontal(|ui| {
                                ui.add(
                                    egui::TextEdit::singleline(&mut draft.default_model)
                                        .desired_width(200.0),
                                );
                                if !tags.models.is_empty() {
                                    egui::ComboBox::from_id_salt("settings_default_model_combo")
                                        .selected_text("Pick...")
                                        .show_ui(ui, |ui| {
                                            for t in &tags.models {
                                                if ui
                                                    .selectable_label(
                                                        draft.default_model == t.name,
                                                        &t.name,
                                                    )
                                                    .clicked()
                                                {
                                                    draft.default_model = t.name.clone();
                                                }
                                            }
                                        });
                                }
                            });
                            ui.end_row();
                        });

                    ui.add_space(4.0);
                    ui.label("Profile System Prompt:");
                    ui.add(
                        egui::TextEdit::multiline(&mut draft.system_prompt)
                            .desired_rows(3)
                            .desired_width(f32::INFINITY),
                    );

                    ui.separator();
                    ui.heading("Client-Side /api/chat Parameters");

                    egui::Grid::new("settings_options_grid")
                        .num_columns(2)
                        .spacing([10.0, 6.0])
                        .show(ui, |ui| {
                            ui.label("stream:");
                            ui.checkbox(&mut draft.stream, "Stream NDJSON tokens");
                            ui.end_row();

                            ui.label("keep_alive:");
                            ui.add(
                                egui::TextEdit::singleline(&mut draft.keep_alive)
                                    .desired_width(180.0)
                                    .hint_text("e.g. 10m, 0, -1 (blank=omit)"),
                            );
                            ui.end_row();

                            ui.label("think:");
                            ui.horizontal_wrapped(|ui| {
                                egui::ComboBox::from_id_salt("settings_think_combo")
                                    .selected_text(draft.think_choice.label())
                                    .show_ui(ui, |ui| {
                                        for choice in [
                                            ThinkChoice::ModelDefault,
                                            ThinkChoice::True,
                                            ThinkChoice::False,
                                            ThinkChoice::Low,
                                            ThinkChoice::Medium,
                                            ThinkChoice::High,
                                        ] {
                                            ui.selectable_value(
                                                &mut draft.think_choice,
                                                choice,
                                                choice.label(),
                                            );
                                        }
                                    });
                                if let Some(s) = show {
                                    if let Some(tcap) = &s.thinking {
                                        let vals = tcap
                                            .values
                                            .iter()
                                            .map(|v| v.to_string())
                                            .collect::<Vec<_>>()
                                            .join(", ");
                                        ui.label(
                                            RichText::new(format!("supported: [{vals}]"))
                                                .small()
                                                .color(theme.text_muted),
                                        );
                                    } else if !s.supports_thinking() {
                                        ui.label(
                                            RichText::new("model has no thinking capability")
                                                .small()
                                                .color(theme.text_muted),
                                        );
                                    }
                                }
                            });
                            ui.end_row();

                            ui.label("num_ctx:");
                            ui.horizontal_wrapped(|ui| {
                                for preset in NUM_CTX_PRESETS {
                                    let active = draft.num_ctx_text.trim() == preset.to_string();
                                    if ui
                                        .selectable_label(active, preset.to_string())
                                        .clicked()
                                    {
                                        draft.num_ctx_text = preset.to_string();
                                    }
                                }
                                ui.add(
                                    egui::TextEdit::singleline(&mut draft.num_ctx_text)
                                        .desired_width(80.0),
                                );
                            });
                            ui.end_row();

                            ui.label("num_predict:");
                            ui.add(
                                egui::TextEdit::singleline(&mut draft.num_predict_text)
                                    .desired_width(120.0)
                                    .hint_text("blank=default (-1=inf)"),
                            );
                            ui.end_row();

                            ui.label("temperature:");
                            ui.add(
                                egui::TextEdit::singleline(&mut draft.temperature_text)
                                    .desired_width(120.0)
                                    .hint_text("e.g. 0.7"),
                            );
                            ui.end_row();

                            ui.label("top_p:");
                            ui.add(
                                egui::TextEdit::singleline(&mut draft.top_p_text)
                                    .desired_width(120.0)
                                    .hint_text("e.g. 0.9"),
                            );
                            ui.end_row();

                            ui.label("top_k:");
                            ui.add(
                                egui::TextEdit::singleline(&mut draft.top_k_text)
                                    .desired_width(120.0)
                                    .hint_text("e.g. 40"),
                            );
                            ui.end_row();

                            ui.label("repeat_penalty:");
                            ui.add(
                                egui::TextEdit::singleline(&mut draft.repeat_penalty_text)
                                    .desired_width(120.0)
                                    .hint_text("e.g. 1.1"),
                            );
                            ui.end_row();

                            ui.label("seed:");
                            ui.add(
                                egui::TextEdit::singleline(&mut draft.seed_text)
                                    .desired_width(120.0)
                                    .hint_text("integer (blank=random)"),
                            );
                            ui.end_row();

                            ui.label("stop sequences:");
                            ui.add(
                                egui::TextEdit::multiline(&mut draft.stop_sequences_text)
                                    .desired_rows(2)
                                    .desired_width(240.0)
                                    .hint_text("One stop sequence per line"),
                            );
                            ui.end_row();
                        });

                    if let Ok(parsed_ctx) = draft.num_ctx_text.trim().parse::<u32>() {
                        if let Some(serving) = show.and_then(|s| s.serving_context_length) {
                            if parsed_ctx > serving {
                                ui.label(
                                    RichText::new(format!(
                                        "Warning: num_ctx ({parsed_ctx}) exceeds server serving_context_length ({serving})"
                                    ))
                                    .small()
                                    .color(theme.danger),
                                );
                            }
                        }
                    }

                    if let Some(err) = &draft.validation_error {
                        ui.label(RichText::new(err).color(theme.danger));
                    }

                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        if ui.button("Save Profile").clicked() {
                            actions.push(UiAction::SaveProfileSettings);
                        }
                        if ui.button("Save & Reconnect").clicked() {
                            actions.push(UiAction::SaveProfileSettings);
                            actions.push(UiAction::ReconnectOllama);
                        }
                    });

                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.heading("Live /api/show");
                        if ui.small_button("Refresh Show").clicked() {
                            actions.push(UiAction::RefreshShow);
                        }
                    });

                    if let Some(s) = show {
                        ui.horizontal_wrapped(|ui| {
                            capability_badge(ui, theme, "vision", s.supports_vision());
                            capability_badge(ui, theme, "tools", s.supports_tools());
                            capability_badge(ui, theme, "thinking", s.supports_thinking());
                        });
                        if let Some(serving) = s.serving_context_length {
                            ui.label(format!("serving_context_length: {serving}"));
                        }
                        if let Some(eff) = s.effective_context_limit() {
                            ui.label(format!("effective_context_limit: {eff}"));
                        }
                        if let Some(details) = &s.details {
                            ui.label(
                                RichText::new(format!(
                                    "family: {} | params: {} | quant: {}",
                                    details.family.as_deref().unwrap_or("-"),
                                    details.parameter_size.as_deref().unwrap_or("-"),
                                    details.quantization_level.as_deref().unwrap_or("-")
                                ))
                                .small()
                                .color(theme.text_muted),
                            );
                        }
                    } else {
                        ui.label(RichText::new("No /api/show data loaded yet.").weak());
                    }

                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.heading("Live /api/ps (Running Models)");
                        if ui.small_button("Refresh PS").clicked() {
                            actions.push(UiAction::RefreshPs);
                        }
                    });

                    if let Some(ps_resp) = ps {
                        if ps_resp.models.is_empty() {
                            ui.label(RichText::new("No models currently loaded in VRAM.").weak());
                        } else {
                            egui::Grid::new("settings_ps_grid")
                                .striped(true)
                                .num_columns(4)
                                .show(ui, |ui| {
                                    ui.strong("Model");
                                    ui.strong("VRAM");
                                    ui.strong("Ctx");
                                    ui.strong("Expires");
                                    ui.end_row();
                                    for rm in &ps_resp.models {
                                        ui.label(&rm.name);
                                        ui.label(format_bytes(rm.size_vram));
                                        ui.label(
                                            rm.context_length
                                                .map(|c| c.to_string())
                                                .unwrap_or_else(|| "-".into()),
                                        );
                                        ui.label(rm.expires_at.as_deref().unwrap_or("-"));
                                        ui.end_row();
                                    }
                                });
                        }
                    } else {
                        ui.label(RichText::new("Click Refresh PS to query /api/ps.").weak());
                    }
                });
        });
}

pub(crate) fn render_device_drawer(
    ctx: &egui::Context,
    open: &mut bool,
    theme: &AppTheme,
    slices: &mut DeviceSliceConfig,
    device_ctx: &DeviceContext,
    rendered_preview: &str,
    actions: &mut Vec<UiAction>,
) {
    if !*open {
        return;
    }

    egui::Window::new("Device Context Inspector")
        .open(open)
        .default_width(520.0)
        .default_height(460.0)
        .resizable(true)
        .show(ctx, |ui| {
            ui.label(
                RichText::new(
                    "Controls which local device slices are injected into the system prompt. \
                     Raw environment variables are NEVER dumped; all output is secret-scrubbed.",
                )
                .small()
                .color(theme.text_muted),
            );
            ui.separator();

            let mut changed = false;
            ui.horizontal_wrapped(|ui| {
                changed |= ui
                    .checkbox(&mut slices.include_os_arch, "OS & Arch")
                    .changed();
                changed |= ui
                    .checkbox(&mut slices.include_hostname, "Hostname")
                    .changed();
                changed |= ui
                    .checkbox(&mut slices.include_shell_cwd, "Shell & CWD")
                    .changed();
                changed |= ui
                    .checkbox(&mut slices.include_elevation, "Elevation")
                    .changed();
                changed |= ui
                    .checkbox(&mut slices.include_dir_listing, "Workspace Listing (max 30)")
                    .changed();
                changed |= ui
                    .checkbox(&mut slices.include_git_summary, "Git Branch & Dirty Count")
                    .changed();
            });

            if changed {
                actions.push(UiAction::RefreshDeviceContext);
            }

            ui.horizontal(|ui| {
                if ui.button("Refresh").clicked() {
                    actions.push(UiAction::RefreshDeviceContext);
                }
                if ui.button("Save Slice Config").clicked() {
                    actions.push(UiAction::SaveDeviceSlices);
                }
                ui.label(
                    RichText::new(format!(
                        "Detected: {} ({}) | Shell: {}",
                        device_ctx.distro, device_ctx.arch, device_ctx.shell
                    ))
                    .small()
                    .color(theme.text_muted),
                );
            });

            ui.separator();
            ui.strong("Inspectable Secret-Redacted Prompt Preview:");
            ScrollArea::vertical()
                .id_salt("device_preview_scroll")
                .show(ui, |ui| {
                    egui::Frame::new()
                        .fill(theme.bg_input)
                        .stroke(Stroke::new(1.0_f32, theme.border))
                        .corner_radius(egui::CornerRadius::same(6))
                        .inner_margin(egui::Margin::same(8))
                        .show(ui, |ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(rendered_preview)
                                        .monospace()
                                        .small()
                                        .color(theme.text_primary),
                                )
                                .selectable(true),
                            );
                        });
                });
        });
}

pub(crate) fn render_knowledge_drawer(
    ctx: &egui::Context,
    open: &mut bool,
    theme: &AppTheme,
    entries: &[KnowledgeEntry],
    editor: &mut KnowledgeEditorDraft,
    fts_query: &mut String,
    fts_results: &[KnowledgeEntry],
    actions: &mut Vec<UiAction>,
) {
    if !*open {
        return;
    }

    egui::Window::new("Knowledge & Rules Manager")
        .open(open)
        .default_width(680.0)
        .default_height(600.0)
        .resizable(true)
        .show(ctx, |ui| {
            ScrollArea::vertical()
                .id_salt("knowledge_drawer_scroll")
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.heading(if editor.editing_id.is_some() {
                            "Edit Knowledge Entry"
                        } else {
                            "Create Knowledge Entry"
                        });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let est = estimate_tokens(&editor.content);
                            pill_badge(
                                ui,
                                &format!("Draft: {est} tokens"),
                                theme.accent_soft,
                                theme.accent,
                            );
                        });
                    });

                    egui::Grid::new("knowledge_editor_grid")
                        .num_columns(2)
                        .spacing([10.0, 6.0])
                        .show(ui, |ui| {
                            ui.label("Title:");
                            ui.add(egui::TextEdit::singleline(&mut editor.title).desired_width(360.0));
                            ui.end_row();

                            ui.label("Slug (@slug):");
                            ui.add(
                                egui::TextEdit::singleline(&mut editor.slug)
                                    .desired_width(240.0)
                                    .hint_text("e.g. ps-utf8"),
                            );
                            ui.end_row();

                            ui.label("Scope:");
                            egui::ComboBox::from_id_salt("knowledge_scope_combo")
                                .selected_text(editor.scope.as_str())
                                .show_ui(ui, |ui| {
                                    for sc in [
                                        KnowledgeScope::Global,
                                        KnowledgeScope::Profile,
                                        KnowledgeScope::OsWindows,
                                        KnowledgeScope::OsLinux,
                                    ] {
                                        ui.selectable_value(&mut editor.scope, sc, sc.as_str());
                                    }
                                });
                            ui.end_row();

                            ui.label("Mode:");
                            ui.horizontal(|ui| {
                                ui.selectable_value(
                                    &mut editor.mode,
                                    KnowledgeMode::AlwaysOn,
                                    "always_on",
                                );
                                ui.selectable_value(
                                    &mut editor.mode,
                                    KnowledgeMode::OnDemand,
                                    "on_demand",
                                );
                                ui.checkbox(&mut editor.enabled, "Enabled");
                            });
                            ui.end_row();

                            ui.label("Tags:");
                            ui.add(
                                egui::TextEdit::singleline(&mut editor.tags)
                                    .desired_width(360.0)
                                    .hint_text("comma or space separated keywords"),
                            );
                            ui.end_row();
                        });

                    ui.label("Markdown / Rule Content:");
                    ui.add(
                        egui::TextEdit::multiline(&mut editor.content)
                            .font(egui::TextStyle::Monospace)
                            .desired_rows(4)
                            .desired_width(f32::INFINITY),
                    );

                    if let Some(err) = &editor.error {
                        ui.label(RichText::new(err).color(theme.danger));
                    }

                    ui.horizontal(|ui| {
                        let save_label = if editor.editing_id.is_some() {
                            "Update Entry"
                        } else {
                            "Create Entry"
                        };
                        if ui.button(save_label).clicked() {
                            actions.push(UiAction::SaveKnowledgeEntry);
                        }
                        if editor.editing_id.is_some() && ui.button("Clear / New").clicked() {
                            *editor = KnowledgeEditorDraft::default();
                        }
                    });

                    ui.separator();
                    ui.heading("FTS5 Search Test (Scoped to Active Profile & OS)");
                    ui.horizontal(|ui| {
                        let edit = ui.add(
                            egui::TextEdit::singleline(fts_query)
                                .desired_width(300.0)
                                .hint_text("Test sanitized FTS5 query (e.g. ps-utf8 --help)"),
                        );
                        if (edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                            || ui.button("Search FTS5").clicked()
                        {
                            actions.push(UiAction::SearchKnowledgeFts(fts_query.clone()));
                        }
                    });

                    if !fts_results.is_empty() {
                        for res in fts_results {
                            ui.label(
                                RichText::new(format!(
                                    "  • @{} — {} [{} | {} | {}t]",
                                    res.slug, res.title, res.scope, res.mode, res.token_estimate
                                ))
                                .small()
                                .color(theme.accent),
                            );
                        }
                    }

                    ui.separator();
                    let total_enabled_tokens: i64 = entries
                        .iter()
                        .filter(|e| e.enabled)
                        .map(|e| e.token_estimate)
                        .sum();
                    ui.horizontal(|ui| {
                        ui.heading(format!("All Saved Entries ({})", entries.len()));
                        pill_badge(
                            ui,
                            &format!("Enabled total: {total_enabled_tokens} tok"),
                            theme.bg_card_alt,
                            theme.text_muted,
                        );
                    });

                    for entry in entries {
                        egui::Frame::new()
                            .fill(theme.bg_card_alt)
                            .stroke(Stroke::new(1.0_f32, theme.border))
                            .corner_radius(egui::CornerRadius::same(6))
                            .inner_margin(egui::Margin::same(8))
                            .show(ui, |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    let mut enabled = entry.enabled;
                                    if ui.checkbox(&mut enabled, "").changed() {
                                        actions.push(UiAction::ToggleKnowledgeEnabled(
                                            entry.id.clone(),
                                            enabled,
                                        ));
                                    }
                                    ui.strong(format!("@{} — {}", entry.slug, entry.title));
                                    pill_badge(
                                        ui,
                                        entry.scope.as_str(),
                                        theme.bg_card,
                                        theme.text_muted,
                                    );
                                    pill_badge(
                                        ui,
                                        entry.mode.as_str(),
                                        theme.accent_soft,
                                        theme.accent,
                                    );
                                    pill_badge(
                                        ui,
                                        &format!("{}t", entry.token_estimate),
                                        theme.bg_card,
                                        theme.text_muted,
                                    );

                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui.small_button("Delete").clicked() {
                                                actions.push(UiAction::DeleteKnowledgeEntry(
                                                    entry.id.clone(),
                                                ));
                                            }
                                            if ui.small_button("Edit").clicked() {
                                                *editor = KnowledgeEditorDraft::from_entry(entry);
                                            }
                                        },
                                    );
                                });
                            });
                        ui.add_space(4.0);
                    }
                });
        });
}

pub(crate) fn render_logs_drawer(
    ctx: &egui::Context,
    open: &mut bool,
    theme: &AppTheme,
    logs: &[CommandLog],
    filter_channel: &mut Option<CommandChannel>,
    filter_decision: &mut Option<CommandDecision>,
    filter_search: &mut String,
    actions: &mut Vec<UiAction>,
) {
    if !*open {
        return;
    }

    egui::Window::new("Command Audit Log Viewer (Immutable)")
        .open(open)
        .default_width(760.0)
        .default_height(520.0)
        .resizable(true)
        .show(ctx, |ui| {
            let mut needs_refresh = false;
            ui.horizontal_wrapped(|ui| {
                ui.label("Channel:");
                egui::ComboBox::from_id_salt("logs_channel_combo")
                    .selected_text(
                        filter_channel
                            .map(|c| c.as_str())
                            .unwrap_or("All"),
                    )
                    .show_ui(ui, |ui| {
                        needs_refresh |= ui
                            .selectable_value(filter_channel, None, "All")
                            .changed();
                        needs_refresh |= ui
                            .selectable_value(
                                filter_channel,
                                Some(CommandChannel::AiRunner),
                                CommandChannel::AiRunner.as_str(),
                            )
                            .changed();
                        needs_refresh |= ui
                            .selectable_value(
                                filter_channel,
                                Some(CommandChannel::InteractivePtyBridge),
                                CommandChannel::InteractivePtyBridge.as_str(),
                            )
                            .changed();
                    });

                ui.label("Decision:");
                egui::ComboBox::from_id_salt("logs_decision_combo")
                    .selected_text(
                        filter_decision
                            .map(|d| d.as_str())
                            .unwrap_or("All"),
                    )
                    .show_ui(ui, |ui| {
                        needs_refresh |= ui
                            .selectable_value(filter_decision, None, "All")
                            .changed();
                        for dec in [
                            CommandDecision::AutoApproved,
                            CommandDecision::UserApproved,
                            CommandDecision::UserEditedApproved,
                            CommandDecision::Rejected,
                            CommandDecision::BlockedCatastrophic,
                        ] {
                            needs_refresh |= ui
                                .selectable_value(filter_decision, Some(dec), dec.as_str())
                                .changed();
                        }
                    });

                ui.label("Search:");
                let search_edit = ui.add(
                    egui::TextEdit::singleline(filter_search)
                        .desired_width(180.0)
                        .hint_text("command / stdout / stderr"),
                );
                if search_edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                    needs_refresh = true;
                }
                if ui.button("Refresh").clicked() || needs_refresh {
                    actions.push(UiAction::RefreshCommandLogs);
                }
            });

            ui.separator();

            ScrollArea::vertical()
                .id_salt("logs_table_scroll")
                .show(ui, |ui| {
                    if logs.is_empty() {
                        ui.label(RichText::new("No command audit logs match filters.").weak());
                        return;
                    }
                    for log in logs {
                        let dec_color = match log.decision {
                            CommandDecision::AutoApproved | CommandDecision::UserApproved => {
                                theme.success
                            }
                            CommandDecision::UserEditedApproved => theme.accent,
                            CommandDecision::Rejected => theme.warning,
                            CommandDecision::BlockedCatastrophic => theme.danger,
                        };
                        egui::Frame::new()
                            .fill(theme.bg_card_alt)
                            .stroke(Stroke::new(1.0_f32, theme.border))
                            .corner_radius(egui::CornerRadius::same(6))
                            .inner_margin(egui::Margin::same(8))
                            .show(ui, |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(
                                        RichText::new(format_epoch_ms(log.created_at))
                                            .small()
                                            .monospace()
                                            .color(theme.text_muted),
                                    );
                                    pill_badge(
                                        ui,
                                        log.channel.as_str(),
                                        theme.bg_card,
                                        theme.text_muted,
                                    );
                                    pill_badge(
                                        ui,
                                        log.safety_mode.as_str(),
                                        theme.accent_soft,
                                        theme.accent,
                                    );
                                    pill_badge(
                                        ui,
                                        log.decision.as_str(),
                                        theme.bg_card,
                                        dec_color,
                                    );
                                    let exit_str = match (log.exit_code, log.timed_out) {
                                        (_, true) => "TIMEOUT".to_string(),
                                        (Some(c), false) => format!("exit {c}"),
                                        (None, false) => "exit -".to_string(),
                                    };
                                    ui.label(
                                        RichText::new(format!(
                                            "{exit_str} | {}ms",
                                            log.duration_ms
                                        ))
                                        .small()
                                        .monospace()
                                        .color(theme.text_muted),
                                    );
                                });

                                ui.add(
                                    egui::Label::new(
                                        RichText::new(&log.command)
                                            .monospace()
                                            .strong()
                                            .color(theme.text_primary),
                                    )
                                    .selectable(true),
                                );
                                ui.label(
                                    RichText::new(format!("cwd: {}", log.cwd))
                                        .small()
                                        .color(theme.text_muted),
                                );

                                if !log.stdout_excerpt.is_empty() || !log.stderr_excerpt.is_empty() {
                                    egui::CollapsingHeader::new(
                                        RichText::new("stdout / stderr").small(),
                                    )
                                    .id_salt(format!("log_out_{}", log.id))
                                    .default_open(false)
                                    .show(ui, |ui| {
                                        if !log.stdout_excerpt.is_empty() {
                                            ui.label(RichText::new("stdout:").small().strong());
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(&log.stdout_excerpt)
                                                        .small()
                                                        .monospace(),
                                                )
                                                .selectable(true),
                                            );
                                        }
                                        if !log.stderr_excerpt.is_empty() {
                                            ui.label(
                                                RichText::new("stderr:")
                                                    .small()
                                                    .strong()
                                                    .color(theme.danger),
                                            );
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(&log.stderr_excerpt)
                                                        .small()
                                                        .monospace()
                                                        .color(theme.danger),
                                                )
                                                .selectable(true),
                                            );
                                        }
                                    });
                                }
                            });
                        ui.add_space(4.0);
                    }
                });
        });
}

fn format_bytes(bytes: Option<u64>) -> String {
    match bytes {
        None => "-".to_string(),
        Some(b) if b >= 1024 * 1024 * 1024 => {
            format!("{:.2} GiB", b as f64 / (1024.0 * 1024.0 * 1024.0))
        }
        Some(b) if b >= 1024 * 1024 => {
            format!("{:.1} MiB", b as f64 / (1024.0 * 1024.0))
        }
        Some(b) => format!("{b} B"),
    }
}

fn format_epoch_ms(ms: i64) -> String {
    match Local.timestamp_millis_opt(ms).single() {
        Some(dt) => {
            let dt: DateTime<Local> = dt;
            dt.format("%Y-%m-%d %H:%M:%S").to_string()
        }
        None => ms.to_string(),
    }
}

pub(crate) fn render_jobs_drawer(
    ctx: &egui::Context,
    open: &mut bool,
    theme: &AppTheme,
    jobs: &[JobSnapshot],
    actions: &mut Vec<UiAction>,
) {
    if !*open {
        return;
    }

    egui::Window::new("Background Jobs")
        .open(open)
        .default_width(680.0)
        .default_height(460.0)
        .resizable(true)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                if ui.small_button("Refresh").clicked() {
                    actions.push(UiAction::RefreshJobs);
                }
                let running_cnt = jobs
                    .iter()
                    .filter(|j| j.status == JobStatus::Running)
                    .count();
                ui.label(
                    RichText::new(format!(
                        "{} total ({running_cnt} running)",
                        jobs.len()
                    ))
                    .small()
                    .color(theme.text_muted),
                );
            });
            ui.separator();

            ScrollArea::vertical()
                .id_salt("bg_jobs_scroll")
                .show(ui, |ui| {
                    if jobs.is_empty() {
                        ui.label(
                            RichText::new(
                                "No background jobs launched yet. Long commands started with background=true appear here.",
                            )
                            .weak()
                            .italics(),
                        );
                        return;
                    }

                    for job in jobs {
                        egui::Frame::new()
                            .fill(theme.bg_card)
                            .stroke(Stroke::new(1.0_f32, theme.border))
                            .corner_radius(egui::CornerRadius::same(6))
                            .inner_margin(egui::Margin::same(8))
                            .show(ui, |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    pill_badge(ui, &job.id, theme.accent_soft, theme.accent);
                                    match job.status {
                                        JobStatus::Running => {
                                            pill_badge(
                                                ui,
                                                "running",
                                                theme.success_soft,
                                                theme.success,
                                            );
                                        }
                                        JobStatus::Exited(Some(code)) => {
                                            let (bg, fg) = if code == 0 {
                                                (theme.accent_soft, theme.accent)
                                            } else {
                                                (theme.danger_soft, theme.danger)
                                            };
                                            pill_badge(ui, &format!("exit {code}"), bg, fg);
                                        }
                                        JobStatus::Exited(None) => {
                                            pill_badge(
                                                ui,
                                                "exited",
                                                theme.bg_card_alt,
                                                theme.text_muted,
                                            );
                                        }
                                        JobStatus::Stopped => {
                                            pill_badge(
                                                ui,
                                                "stopped",
                                                theme.warning_soft,
                                                theme.warning,
                                            );
                                        }
                                    }
                                    ui.label(
                                        RichText::new(format!("{:.1}s", job.elapsed_ms as f64 / 1000.0))
                                            .small()
                                            .monospace()
                                            .color(theme.text_muted),
                                    );

                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if job.status == JobStatus::Running
                                                && ui
                                                    .small_button("Stop")
                                                    .on_hover_text("Kill background process tree")
                                                    .clicked()
                                            {
                                                actions.push(UiAction::StopBackgroundJob(
                                                    job.id.clone(),
                                                ));
                                            }
                                            if (!job.stdout_tail.is_empty()
                                                || !job.stderr_tail.is_empty())
                                                && ui
                                                    .small_button("Send Tail to Chat")
                                                    .clicked()
                                            {
                                                actions.push(UiAction::SendJobTailToChat(
                                                    job.id.clone(),
                                                ));
                                            }
                                        },
                                    );
                                });

                                ui.add(
                                    egui::Label::new(
                                        RichText::new(&job.command)
                                            .monospace()
                                            .strong()
                                            .color(theme.text_primary),
                                    )
                                    .selectable(true),
                                );
                                ui.label(
                                    RichText::new(format!("cwd: {}", job.cwd.display()))
                                        .small()
                                        .color(theme.text_muted),
                                );

                                if !job.stdout_tail.is_empty() || !job.stderr_tail.is_empty() {
                                    egui::CollapsingHeader::new(
                                        RichText::new("output tail").small(),
                                    )
                                    .id_salt(format!("job_tail_{}", job.id))
                                    .default_open(job.status == JobStatus::Running)
                                    .show(ui, |ui| {
                                        if !job.stdout_tail.is_empty() {
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(&job.stdout_tail)
                                                        .small()
                                                        .monospace(),
                                                )
                                                .selectable(true),
                                            );
                                        }
                                        if !job.stderr_tail.is_empty() {
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(&job.stderr_tail)
                                                        .small()
                                                        .monospace()
                                                        .color(theme.danger),
                                                )
                                                .selectable(true),
                                            );
                                        }
                                    });
                                }
                            });
                        ui.add_space(4.0);
                    }
                });
        });
}
