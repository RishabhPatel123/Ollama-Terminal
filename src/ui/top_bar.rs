use std::path::PathBuf;

use egui::{Color32, RichText, Ui};

use crate::ollama::budget::ContextBudgetReport;
use crate::ollama::types::{ShowResponse, TagsResponse};
use crate::storage::models::{Profile, SafetyMode};
use crate::ui::theme::{capability_badge, pill_badge, AppTheme, ThemeMode};
use crate::ui::{ConnectionStatus, NewProfileDraft, UiAction};

pub struct TopBarView<'a> {
    pub theme: &'a AppTheme,
    pub theme_mode: ThemeMode,
    pub profiles: &'a [Profile],
    pub active_profile_id: &'a str,
    pub new_profile_draft: &'a mut Option<NewProfileDraft>,
    pub base_url_input: &'a mut String,
    pub connection_status: &'a ConnectionStatus,
    pub tags: &'a TagsResponse,
    pub active_model: &'a str,
    pub show: Option<&'a ShowResponse>,
    pub show_loading: bool,
    pub ps_loading: bool,
    pub remote_cpu_only: bool,
    pub can_compact: bool,
    pub is_compacting: bool,
    pub safety_mode: SafetyMode,
    pub cwd_input: &'a mut String,
    pub budget: &'a ContextBudgetReport,
    pub show_settings: &'a mut bool,
    pub show_device: &'a mut bool,
    pub show_rules: &'a mut bool,
    pub show_logs: &'a mut bool,
    pub show_jobs: &'a mut bool,
    pub running_jobs_count: usize,
    pub show_terminal: &'a mut bool,
}

pub(crate) fn render(ui: &mut Ui, view: TopBarView<'_>, actions: &mut Vec<UiAction>) {
    let theme = view.theme;

    // Row 1: Profile, base_url + Reconnect, Model + capability badges + [Show]/[PS]
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Profile:").strong().color(theme.text_muted));
        let active_name = view
            .profiles
            .iter()
            .find(|p| p.id == view.active_profile_id)
            .map(|p| p.name.as_str())
            .unwrap_or("Default");

        egui::ComboBox::from_id_salt("top_bar_profile_combo")
            .selected_text(active_name)
            .width(120.0)
            .show_ui(ui, |ui| {
                for prof in view.profiles {
                    let selected = prof.id == view.active_profile_id;
                    if ui.selectable_label(selected, &prof.name).clicked() && !selected {
                        actions.push(UiAction::SwitchProfile(prof.id.clone()));
                    }
                }
            });

        if ui.small_button("+ New").on_hover_text("Create a new connection profile").clicked() {
            *view.new_profile_draft = Some(NewProfileDraft {
                name: String::new(),
                base_url: view.base_url_input.clone(),
            });
        }

        let can_delete = view.profiles.len() > 1;
        if ui
            .add_enabled(can_delete, egui::Button::new("Delete").small())
            .on_hover_text(if can_delete {
                "Delete active profile"
            } else {
                "Cannot delete the only profile"
            })
            .clicked()
        {
            actions.push(UiAction::DeleteProfile(view.active_profile_id.to_string()));
        }

        ui.separator();

        ui.label(RichText::new("URL:").strong().color(theme.text_muted));
        let url_edit = ui
            .add(
                egui::TextEdit::singleline(view.base_url_input)
                    .desired_width(300.0)
                    .hint_text("https://xxxx.trycloudflare.com"),
            )
            .on_hover_text(view.base_url_input.as_str());
        if url_edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
            actions.push(UiAction::ReconnectOllama);
        }

        let is_connecting = matches!(view.connection_status, ConnectionStatus::Connecting);
        if ui
            .add_enabled(!is_connecting, egui::Button::new("Reconnect"))
            .on_hover_text("Apply base_url and probe /api/tags + /api/ps")
            .clicked()
        {
            actions.push(UiAction::ReconnectOllama);
        }
        if ui
            .add_enabled(!is_connecting, egui::Button::new("Paste URL").small())
            .on_hover_text("Paste Ollama URL from clipboard and reconnect")
            .clicked()
        {
            actions.push(UiAction::PasteUrlAndReconnect);
        }

        match view.connection_status {
            ConnectionStatus::Disconnected => {
                pill_badge(ui, "Offline", theme.bg_card_alt, theme.text_muted);
            }
            ConnectionStatus::Connecting => {
                pill_badge(ui, "Probing...", theme.warning_soft, theme.warning);
            }
            ConnectionStatus::Connected => {
                pill_badge(ui, "Online", theme.success_soft, theme.success);
            }
            ConnectionStatus::Error(err) => {
                if ui
                    .add(
                        egui::Button::new(RichText::new("Error").small().strong().color(theme.danger))
                            .fill(theme.danger_soft),
                    )
                    .on_hover_text(format!("{err}\n(Click to show full message)"))
                    .clicked()
                {
                    actions.push(UiAction::Toast(format!("Connection error: {err}")));
                }
            }
        }

        ui.separator();

        ui.label(RichText::new("Model:").strong().color(theme.text_muted));
        let model_label = if view.active_model.trim().is_empty() {
            "(select model)"
        } else {
            view.active_model
        };
        egui::ComboBox::from_id_salt("top_bar_model_combo")
            .selected_text(model_label)
            .width(200.0)
            .show_ui(ui, |ui| {
                if view.tags.models.is_empty() {
                    ui.label(RichText::new("No models fetched (/api/tags)").weak());
                } else {
                    for tag in &view.tags.models {
                        let selected = tag.name == view.active_model;
                        if ui.selectable_label(selected, &tag.name).clicked() {
                            actions.push(UiAction::SelectModel(tag.name.clone()));
                        }
                    }
                }
            });

        if let Some(show) = view.show {
            capability_badge(ui, theme, "vision", show.supports_vision());
            capability_badge(ui, theme, "tools", show.supports_tools());
            capability_badge(ui, theme, "thinking", show.supports_thinking());
        } else {
            pill_badge(ui, "no /api/show", theme.bg_card_alt, theme.text_muted);
        }

        if view.remote_cpu_only {
            ui.scope(|ui| {
                pill_badge(ui, "CPU (0 VRAM)", theme.warning_soft, theme.warning);
            })
            .response
            .on_hover_text(
                "Remote /api/ps reports size_vram = 0 (running on CPU). Responses and prompt eval will be slow; switch remote runtime to GPU or lower num_ctx in Settings.",
            );
        }

        if ui
            .add_enabled(
                !view.show_loading && !view.active_model.trim().is_empty(),
                egui::Button::new("Show").small(),
            )
            .on_hover_text("Inspect /api/show capabilities and open Settings")
            .clicked()
        {
            actions.push(UiAction::RefreshShow);
            *view.show_settings = true;
        }
        if ui
            .add_enabled(!view.ps_loading, egui::Button::new("PS").small())
            .on_hover_text("Fetch /api/ps running models & open Settings")
            .clicked()
        {
            actions.push(UiAction::RefreshPs);
            *view.show_settings = true;
        }
    });

    // Inline "+ New Profile" bar if active
    if let Some(draft) = view.new_profile_draft {
        ui.separator();
        let mut cancel_draft = false;
        let mut submit_draft = false;
        ui.horizontal(|ui| {
            ui.label(RichText::new("New Profile Name:").strong());
            ui.add(
                egui::TextEdit::singleline(&mut draft.name)
                    .desired_width(140.0)
                    .hint_text("e.g. Colab Tunnel"),
            );
            ui.label("URL:");
            ui.add(
                egui::TextEdit::singleline(&mut draft.base_url)
                    .desired_width(220.0)
                    .hint_text("https://xxxx.trycloudflare.com"),
            );
            if ui.button("Create").clicked() && !draft.name.trim().is_empty() {
                submit_draft = true;
            }
            if ui.button("Cancel").clicked() {
                cancel_draft = true;
            }
        });
        if submit_draft {
            actions.push(UiAction::CreateProfile {
                name: draft.name.trim().to_string(),
                base_url: draft.base_url.trim().to_string(),
            });
            *view.new_profile_draft = None;
        } else if cancel_draft {
            *view.new_profile_draft = None;
        }
    }

    ui.separator();

    // Row 2: SafetyMode, cwd display/picker, Context Budget Gauge, Drawer & Panel toggles
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Safety:").strong().color(theme.text_muted));
        for mode in [SafetyMode::Review, SafetyMode::Auto, SafetyMode::Turbo] {
            let selected = view.safety_mode == mode;
            let text_color = match mode {
                SafetyMode::Review => theme.accent,
                SafetyMode::Auto => theme.warning,
                SafetyMode::Turbo => theme.danger,
            };
            let btn = egui::Button::new(
                RichText::new(mode.as_str()).strong().color(if selected {
                    text_color
                } else {
                    theme.text_primary
                }),
            )
            .selected(selected);
            let tooltip = match mode {
                SafetyMode::Review => "Review: Prompt before every tool execution",
                SafetyMode::Auto => "Auto: Auto-run read-only & safe workspace ops; escalate risky ops",
                SafetyMode::Turbo => "Turbo: Auto-run with step/loop circuit breaker (never catastrophic)",
            };
            if ui.add(btn).on_hover_text(tooltip).clicked() && !selected {
                actions.push(UiAction::SetSafetyMode(mode));
            }
        }

        ui.separator();

        ui.label(RichText::new("CWD:").strong().color(theme.text_muted));
        let cwd_edit = ui
            .add(
                egui::TextEdit::singleline(view.cwd_input)
                    .font(egui::TextStyle::Monospace)
                    .desired_width(210.0),
            )
            .on_hover_text(view.cwd_input.as_str());
        if cwd_edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
            let candidate = PathBuf::from(view.cwd_input.trim());
            actions.push(UiAction::SetCwd(candidate));
        }
        if ui
            .small_button("Pick...")
            .on_hover_text("Select working directory")
            .clicked()
        {
            actions.push(UiAction::PickCwdFolder);
        }

        ui.separator();

        // Live Context Budget Gauge + Compact Memory trigger (>= 50%)
        render_context_budget_gauge(
            ui,
            theme,
            view.budget,
            view.can_compact,
            view.is_compacting,
            actions,
        );

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui
                .small_button(view.theme_mode.toggle().label())
                .on_hover_text("Toggle Dark / Light theme")
                .clicked()
            {
                actions.push(UiAction::ToggleTheme);
            }

            ui.toggle_value(view.show_terminal, "Terminal")
                .on_hover_text("Toggle Interactive PTY Terminal pane");
            let jobs_label = if view.running_jobs_count > 0 {
                format!("Jobs ({})", view.running_jobs_count)
            } else {
                "Jobs".to_string()
            };
            ui.toggle_value(view.show_jobs, jobs_label)
                .on_hover_text("Managed Background Jobs");
            ui.toggle_value(view.show_logs, "Logs")
                .on_hover_text("Command Audit Log Viewer");
            ui.toggle_value(view.show_rules, "Rules")
                .on_hover_text("Knowledge & Rules Manager");
            ui.toggle_value(view.show_device, "Device")
                .on_hover_text("Device Context Inspector");
            ui.toggle_value(view.show_settings, "Settings")
                .on_hover_text("Ollama Client & Profile Settings");
        });
    });
}

fn render_context_budget_gauge(
    ui: &mut Ui,
    theme: &AppTheme,
    budget: &ContextBudgetReport,
    can_compact: bool,
    is_compacting: bool,
    actions: &mut Vec<UiAction>,
) {
    let util = budget.utilization.clamp(0.0, 1.0);
    let pct = (budget.utilization * 100.0).round() as u32;

    let bar_color = if budget.critical {
        theme.danger
    } else if budget.warn_high {
        theme.warning
    } else {
        theme.accent
    };

    ui.label(RichText::new("Ctx:").strong().color(theme.text_muted));
    let label = format!(
        "{} / {} ({}%)",
        format_k(budget.total_tokens),
        format_k(budget.effective_num_ctx),
        pct
    );

    let bar = egui::ProgressBar::new(util)
        .desired_width(175.0)
        .fill(bar_color)
        .text(RichText::new(&label).small().color(Color32::WHITE));

    let resp = ui.add(bar);
    resp.on_hover_ui(|ui| {
        ui.strong("Context Budget Breakdown");
        ui.label(format!("Base system: {} tok", budget.base_system_tokens));
        ui.label(format!("Device context: {} tok", budget.device_context_tokens));
        ui.label(format!("Always-on rules: {} tok", budget.always_on_rules_tokens));
        ui.label(format!("@knowledge attached: {} tok", budget.attached_knowledge_tokens));
        ui.label(format!("Tool schemas: {} tok", budget.tool_schema_tokens));
        ui.label(format!("History + draft: {} tok", budget.conversation_history_tokens));
        ui.separator();
        ui.label(format!(
            "Total: {} / {} tok (remaining: {})",
            budget.total_tokens, budget.effective_num_ctx, budget.remaining_tokens
        ));
        if let Some(serving) = budget.serving_context_length {
            ui.label(format!("Server serving_context_length: {serving}"));
        }
    });

    if budget.critical {
        pill_badge(ui, "CTX >=95%", theme.danger_soft, theme.danger);
    } else if budget.warn_high {
        pill_badge(ui, "CTX >=80%", theme.warning_soft, theme.warning);
    }

    if is_compacting {
        pill_badge(ui, "Compacting...", theme.warning_soft, theme.warning);
    } else if budget.compact_available && can_compact {
        let label = format!("Compact ({pct}%)");
        if ui
            .add(
                egui::Button::new(RichText::new(label).small().strong().color(theme.accent))
                    .fill(theme.accent_soft),
            )
            .on_hover_text(
                "Use the AI model to compact older messages into memory (auto-triggers at 90%)",
            )
            .clicked()
        {
            actions.push(UiAction::CompactThreadMemory);
        }
    }

    if budget.exceeds_serving_limit {
        if let Some(serving) = budget.serving_context_length {
            ui.scope(|ui| {
                pill_badge(ui, "num_ctx > serving", theme.danger_soft, theme.danger);
            })
            .response
            .on_hover_text(format!(
                "Configured num_ctx ({}) exceeds server serving_context_length ({})",
                budget.effective_num_ctx, serving
            ));
        }
    }
}

fn format_k(tokens: u32) -> String {
    if tokens >= 1000 {
        format!("{:.1}k", tokens as f32 / 1000.0)
    } else {
        tokens.to_string()
    }
}
