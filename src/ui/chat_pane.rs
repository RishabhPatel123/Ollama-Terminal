use std::collections::HashMap;
use std::path::PathBuf;

use egui::{Color32, Key, RichText, ScrollArea, Stroke, Ui};
use serde_json::Value;

use crate::agent::prompt::extract_at_slugs;
use crate::agent::{ApprovalResponse, GoalProgress};
use crate::ollama::budget::ContextBudgetReport;
use crate::ollama::types::{OllamaToolCall, ShowResponse};
use crate::storage::models::{
    Attachment, CommandDecision, KnowledgeEntry, Message, MessageRole, Thread,
};
use crate::tools::{TOOL_RUN_COMMAND, TOOL_WRITE_FILE};
use crate::ui::drawers::ThinkChoice;
use crate::ui::markdown::render_markdown;
use crate::ui::theme::{pill_badge, risk_badge, AppTheme};
use crate::ui::{PendingApprovalUi, PendingVisionImage, StreamingTurnState, UiAction};

pub struct ChatPaneView<'a> {
    pub theme: &'a AppTheme,
    pub active_model: &'a str,
    pub show: Option<&'a ShowResponse>,
    pub remote_cpu_only: bool,
    pub active_thread: &'a Thread,
    pub budget: &'a ContextBudgetReport,
    pub is_compacting: bool,
    pub device_summary: &'a str,
    pub messages: &'a [Message],
    pub attachments_by_msg: &'a HashMap<String, Vec<Attachment>>,
    pub thumbnail_textures: &'a HashMap<String, egui::TextureHandle>,
    pub streaming: Option<&'a StreamingTurnState>,
    pub goal_progress: Option<&'a GoalProgress>,
    pub pending_approval: &'a mut Option<PendingApprovalUi>,
    pub circuit_breaker_reason: &'a mut Option<String>,
    pub blocked_notice: &'a mut Option<String>,
    pub turn_error: &'a mut Option<String>,
    pub capability_notices: &'a [String],
    pub composer_text: &'a mut String,
    pub manual_image_path: &'a mut String,
    pub show_manual_image_input: &'a mut bool,
    pub pending_images: &'a [PendingVisionImage],
    pub scoped_knowledge: &'a [KnowledgeEntry],
    pub at_picker_open: &'a mut bool,
    pub think_choice: ThinkChoice,
    pub tools_enabled: &'a mut bool,
    pub enter_to_send: &'a mut bool,
    pub can_retry: bool,
    pub is_agent_running: bool,
}

pub(crate) fn render(ui: &mut Ui, mut view: ChatPaneView<'_>, actions: &mut Vec<UiAction>) {
    let theme = view.theme;

    // Top status strip inside Chat Workspace
    ui.horizontal_wrapped(|ui| {
        pill_badge(ui, view.device_summary, theme.bg_card_alt, theme.text_muted);

        if let Some(show) = view.show {
            if !show.supports_tools() {
                pill_badge(
                    ui,
                    "Tools unsupported by model",
                    theme.warning_soft,
                    theme.warning,
                );
            }
            if !show.supports_vision() {
                pill_badge(ui, "No Vision", theme.bg_card_alt, theme.text_muted);
            }
        }

        if view.is_compacting {
            pill_badge(ui, "Compacting memory...", theme.warning_soft, theme.warning);
        } else if view.is_agent_running {
            let secs = view
                .streaming
                .map_or(0, |s| s.started_at.elapsed().as_secs());
            pill_badge(
                ui,
                &format!("Streaming... ({secs}s)"),
                theme.accent_soft,
                theme.accent,
            );
        } else if view.budget.compact_available
            && !view.active_model.trim().is_empty()
            && view
                .messages
                .iter()
                .any(|m| m.seq > view.active_thread.compacted_until_seq)
        {
            let pct = (view.budget.utilization * 100.0).round() as u32;
            if ui
                .add(
                    egui::Button::new(
                        RichText::new(format!("Compact Memory ({pct}%)"))
                            .small()
                            .strong()
                            .color(theme.accent),
                    )
                    .fill(theme.accent_soft),
                )
                .on_hover_text(
                    "Summarize older turns into persistent AI memory while keeping full chat history visible (auto-triggers at 90%)",
                )
                .clicked()
            {
                actions.push(UiAction::CompactThreadMemory);
            }
        }
        if view.remote_cpu_only {
            pill_badge(
                ui,
                "Remote CPU-only (0 VRAM)",
                theme.warning_soft,
                theme.warning,
            );
        }
    });

    for notice in view.capability_notices {
        ui.label(RichText::new(format!("Info: {notice}")).small().color(theme.warning));
    }

    ui.separator();

    // Handle drag-and-drop image files onto chat pane
    let dropped_paths: Vec<PathBuf> = ui.ctx().input(|i| {
        i.raw
            .dropped_files
            .iter()
            .filter_map(|f| f.path.clone())
            .collect()
    });
    if !dropped_paths.is_empty() {
        let vision_ok = view.show.is_some_and(|s| s.supports_vision());
        for p in dropped_paths {
            if vision_ok {
                actions.push(UiAction::AddVisionImagePath(p));
            } else {
                actions.push(UiAction::Toast(
                    "Ignored dropped image: active model lacks 'vision' capability.".to_string(),
                ));
            }
        }
    }

    // Reserve space for bottom composer + active inline gates
    let composer_reserve = if view.pending_approval.is_some()
        || view.circuit_breaker_reason.is_some()
        || view.blocked_notice.is_some()
        || view.turn_error.is_some()
    {
        365.0
    } else {
        215.0
    };
    let history_height = (ui.available_height() - composer_reserve).max(140.0);

    ScrollArea::vertical()
        .id_salt("chat_messages_scroll")
        .max_height(history_height)
        .stick_to_bottom(true)
        .auto_shrink([false, false])
        .show(ui, |ui| {
            if view.messages.is_empty() && view.streaming.is_none() {
                egui::Frame::new()
                    .fill(theme.bg_card)
                    .stroke(Stroke::new(1.0_f32, theme.border))
                    .corner_radius(egui::CornerRadius::same(8))
                    .inner_margin(egui::Margin::same(16))
                    .show(ui, |ui| {
                        ui.heading(RichText::new("Ready").color(theme.accent));
                        ui.label(
                            RichText::new(
                                "Connect to a remote Ollama URL, select a model, and ask a question.\n\
                                 Use @slug to attach local knowledge or the terminal pane for interactive shell work.",
                            )
                            .color(theme.text_muted),
                        );
                    });
            }

            if let Some(summary) = view
                .active_thread
                .compacted_summary
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                egui::Frame::new()
                    .fill(theme.bg_card_alt)
                    .stroke(Stroke::new(1.0_f32, theme.accent.gamma_multiply(0.5)))
                    .corner_radius(egui::CornerRadius::same(8))
                    .inner_margin(egui::Margin::same(10))
                    .show(ui, |ui| {
                        egui::CollapsingHeader::new(
                            RichText::new(format!(
                                "Compacted Memory (up to #{} | {} tok)",
                                view.active_thread.compacted_until_seq,
                                view.active_thread.compacted_token_estimate
                            ))
                            .small()
                            .strong()
                            .color(theme.accent),
                        )
                        .id_salt(format!("compacted_mem_{}", view.active_thread.id))
                        .default_open(false)
                        .show(ui, |ui| {
                            render_markdown(
                                ui,
                                theme,
                                summary,
                                &format!("md_compacted_{}", view.active_thread.id),
                                actions,
                            );
                        });
                    });
                ui.add_space(6.0);
            }

            let cutoff_seq = view.active_thread.compacted_until_seq;
            let mut idx = 0usize;
            while idx < view.messages.len() {
                let first_is_compacted = cutoff_seq > 0 && view.messages[idx].seq <= cutoff_seq;
                if is_background_step(&view.messages[idx]) {
                    let mut end = idx + 1;
                    while end < view.messages.len()
                        && is_background_step(&view.messages[end])
                        && (cutoff_seq > 0 && view.messages[end].seq <= cutoff_seq)
                            == first_is_compacted
                    {
                        end += 1;
                    }
                    render_background_step_group(
                        ui,
                        theme,
                        &view.messages[idx..end],
                        actions,
                    );
                    idx = end;
                } else {
                    render_persisted_message(
                        ui,
                        theme,
                        &view.messages[idx],
                        view.attachments_by_msg.get(&view.messages[idx].id),
                        view.thumbnail_textures,
                        actions,
                    );
                    idx += 1;
                }

                let prev_seq = view.messages[idx - 1].seq;
                let next_is_active = view.messages.get(idx).is_some_and(|n| n.seq > cutoff_seq);
                if cutoff_seq > 0 && prev_seq <= cutoff_seq && next_is_active {
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "--- Compacted into Memory above (#1..#{cutoff_seq}); active prompt starts below ---"
                            ))
                            .small()
                            .color(theme.text_muted),
                        );
                    });
                }
                ui.add_space(6.0);
            }

            if let Some(stream) = view.streaming {
                render_streaming_turn(
                    ui,
                    theme,
                    stream,
                    view.goal_progress,
                    view.remote_cpu_only,
                    actions,
                );
            }
        });

    ui.separator();

    // Inline Error / Blocked / Circuit Breaker / Approval Cards
    if let Some(err) = view.turn_error.clone() {
        render_turn_error_card(ui, theme, &err, view.turn_error, view.can_retry, actions);
        ui.add_space(4.0);
    }

    if let Some(reason) = view.blocked_notice.clone() {
        render_blocked_card(ui, theme, &reason, view.blocked_notice);
        ui.add_space(4.0);
    }

    if let Some(reason) = view.circuit_breaker_reason.clone() {
        render_circuit_breaker_card(ui, theme, &reason, actions);
        ui.add_space(4.0);
    }

    if let Some(approval) = view.pending_approval.as_mut() {
        if let Some(response) = render_approval_card(ui, theme, approval) {
            actions.push(UiAction::RespondApproval(response));
        }
        ui.add_space(4.0);
    }

    // Composer Area
    render_composer(ui, &mut view, actions);
}

fn render_persisted_message(
    ui: &mut Ui,
    theme: &AppTheme,
    msg: &Message,
    attachments: Option<&Vec<Attachment>>,
    thumbnails: &HashMap<String, egui::TextureHandle>,
    actions: &mut Vec<UiAction>,
) {
    match msg.role {
        MessageRole::User => {
            egui::Frame::new()
                .fill(theme.user_card_bg)
                .stroke(Stroke::new(1.0_f32, theme.accent.gamma_multiply(0.35)))
                .corner_radius(egui::CornerRadius::same(8))
                .inner_margin(egui::Margin::same(10))
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        pill_badge(ui, "You", theme.accent_soft, theme.accent);
                        for slug in extract_at_slugs(&msg.content) {
                            pill_badge(
                                ui,
                                &format!("@{slug}"),
                                theme.bg_card_alt,
                                theme.accent,
                            );
                        }
                        if !msg.content.trim().is_empty() {
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.small_button("Copy").clicked() {
                                    actions.push(UiAction::CopyToClipboard(msg.content.clone()));
                                }
                            });
                        }
                    });
                    if !msg.content.trim().is_empty() {
                        ui.add_space(4.0);
                        ui.add(
                            egui::Label::new(RichText::new(&msg.content).color(theme.text_primary))
                                .selectable(true),
                        );
                    }
                    if let Some(atts) = attachments {
                        if !atts.is_empty() {
                            ui.add_space(6.0);
                            ui.horizontal_wrapped(|ui| {
                                for att in atts {
                                    if let Some(tex) = thumbnails.get(&att.id) {
                                        let size = fit_thumb(att.width as f32, att.height as f32, 96.0);
                                        ui.image((tex.id(), size))
                                            .on_hover_text(format!(
                                                "{} ({}x{}, {} B)",
                                                att.original_name, att.width, att.height, att.byte_size
                                            ));
                                    } else {
                                        pill_badge(
                                            ui,
                                            &format!("IMG: {}", att.original_name),
                                            theme.bg_card_alt,
                                            theme.text_muted,
                                        );
                                    }
                                }
                            });
                        }
                    }
                });
        }

        MessageRole::Assistant => {
            egui::Frame::new()
                .fill(theme.assistant_card_bg)
                .stroke(Stroke::new(1.0_f32, theme.border))
                .corner_radius(egui::CornerRadius::same(8))
                .inner_margin(egui::Margin::same(10))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        pill_badge(ui, "Assistant", theme.bg_card_alt, theme.text_primary);
                        if !msg.content.trim().is_empty() {
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui
                                    .small_button("Copy")
                                    .on_hover_text("Copy entire assistant response")
                                    .clicked()
                                {
                                    actions.push(UiAction::CopyToClipboard(msg.content.clone()));
                                }
                            });
                        }
                    });

                    if let Some(thinking) = msg.thinking.as_deref().filter(|s| !s.trim().is_empty()) {
                        ui.add_space(4.0);
                        egui::Frame::new()
                            .fill(theme.thinking_bg)
                            .corner_radius(egui::CornerRadius::same(6))
                            .inner_margin(egui::Margin::same(6))
                            .show(ui, |ui| {
                                let char_count = thinking.chars().count();
                                egui::CollapsingHeader::new(
                                    RichText::new(format!("Thinking Trace ({char_count} chars)"))
                                        .small()
                                        .strong()
                                        .color(theme.text_muted),
                                )
                                .id_salt(format!("think_{}", msg.id))
                                .default_open(false)
                                .show(ui, |ui| {
                                    ScrollArea::vertical()
                                        .id_salt(format!("think_scroll_{}", msg.id))
                                        .max_height(220.0)
                                        .auto_shrink([false, true])
                                        .show(ui, |ui| {
                                            ui.add(
                                                egui::Label::new(
                                                    RichText::new(thinking)
                                                        .small()
                                                        .monospace()
                                                        .color(theme.text_muted),
                                                )
                                                .selectable(true),
                                            );
                                        });
                                });
                            });
                    }

                    if !msg.content.trim().is_empty() {
                        ui.add_space(4.0);
                        render_markdown(
                            ui,
                            theme,
                            &msg.content,
                            &format!("md_msg_{}", msg.id),
                            actions,
                        );
                    }

                    if let Some(tc_json) = msg.tool_calls_json.as_deref() {
                        if let Ok(calls) = serde_json::from_str::<Vec<OllamaToolCall>>(tc_json) {
                            for (idx, call) in calls.iter().enumerate() {
                                ui.add_space(4.0);
                                render_tool_call_card(
                                    ui,
                                    theme,
                                    &call.function.name,
                                    &call.function.arguments,
                                    &format!("tc_{}_{}", msg.id, idx),
                                    actions,
                                );
                            }
                        }
                    }
                });
        }

        MessageRole::Tool => {
            let tool_name = msg.tool_name.as_deref().unwrap_or("tool");
            let is_err = is_tool_error_output(&msg.content);

            egui::Frame::new()
                .fill(theme.tool_card_bg)
                .stroke(Stroke::new(
                    1.0_f32,
                    if is_err {
                        theme.warning.gamma_multiply(0.5)
                    } else {
                        theme.border
                    },
                ))
                .corner_radius(egui::CornerRadius::same(6))
                .inner_margin(egui::Margin::same(8))
                .show(ui, |ui| {
                    let status = if is_err { "error" } else { "ok" };
                    let header_text = format!("Output: {tool_name} ({status})");
                    egui::CollapsingHeader::new(
                        RichText::new(header_text).small().strong().color(if is_err {
                            theme.warning
                        } else {
                            theme.success
                        }),
                    )
                    .id_salt(format!("tool_out_{}", msg.id))
                    .default_open(false)
                    .show(ui, |ui| {
                        ui.add(
                            egui::Label::new(
                                RichText::new(&msg.content)
                                    .small()
                                    .monospace()
                                    .color(theme.text_primary),
                            )
                            .selectable(true),
                        );
                    });
                });
        }

        MessageRole::System => {
            egui::Frame::new()
                .fill(theme.bg_card_alt)
                .corner_radius(egui::CornerRadius::same(6))
                .inner_margin(egui::Margin::same(8))
                .show(ui, |ui| {
                    pill_badge(ui, "System", theme.bg_card, theme.text_muted);
                    ui.label(RichText::new(&msg.content).small().color(theme.text_muted));
                });
        }
    }
}

fn render_streaming_turn(
    ui: &mut Ui,
    theme: &AppTheme,
    stream: &StreamingTurnState,
    goal_progress: Option<&GoalProgress>,
    remote_cpu_only: bool,
    actions: &mut Vec<UiAction>,
) {
    let elapsed_secs = stream.started_at.elapsed().as_secs();
    egui::Frame::new()
        .fill(theme.assistant_card_bg)
        .stroke(Stroke::new(1.0_f32, theme.accent))
        .corner_radius(egui::CornerRadius::same(8))
        .inner_margin(egui::Margin::same(10))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                pill_badge(ui, "Assistant (live)", theme.accent_soft, theme.accent);
                ui.spinner();
                if let Some(gp) = goal_progress {
                    let show_loop = gp.max_iterations > 0
                        && (gp.iteration > 1
                            || gp.total_steps > 0
                            || !gp.plan_steps.is_empty()
                            || gp.consecutive_failures > 0
                            || gp.active_jobs > 0);
                    if show_loop {
                        pill_badge(
                            ui,
                            &format!("Loop {}/{}", gp.iteration, gp.max_iterations),
                            theme.bg_card_alt,
                            theme.text_muted,
                        );
                    }
                    if gp.consecutive_failures > 0 {
                        pill_badge(
                            ui,
                            &format!("{} err (branching)", gp.consecutive_failures),
                            theme.warning_soft,
                            theme.warning,
                        );
                    }
                    if gp.active_jobs > 0 {
                        pill_badge(
                            ui,
                            &format!("{} bg job", gp.active_jobs),
                            theme.accent_soft,
                            theme.accent,
                        );
                    }
                }
                if stream.thinking.is_empty()
                    && stream.content.is_empty()
                    && stream.tool_cards.is_empty()
                {
                    let wait_msg = if remote_cpu_only {
                        format!(
                            "Waiting for remote CPU prompt evaluation ({elapsed_secs}s) — 0 VRAM detected..."
                        )
                    } else {
                        format!("Waiting for model response ({elapsed_secs}s)...")
                    };
                    ui.label(RichText::new(wait_msg).small().color(theme.text_muted));
                } else if !stream.thinking.is_empty() && stream.content.is_empty() {
                    let chars = stream.thinking.chars().count();
                    ui.label(
                        RichText::new(format!("Thinking ({elapsed_secs}s, {chars} chars)..."))
                            .small()
                            .color(theme.accent),
                    );
                } else {
                    ui.label(
                        RichText::new(format!("{elapsed_secs}s"))
                            .small()
                            .color(theme.text_muted),
                    );
                }
            });

            if let Some(gp) = goal_progress {
                if !gp.plan_steps.is_empty() {
                    ui.add_space(4.0);
                    egui::Frame::new()
                        .fill(theme.bg_card_alt)
                        .corner_radius(egui::CornerRadius::same(6))
                        .inner_margin(egui::Margin::same(6))
                        .show(ui, |ui| {
                            let done_cnt = gp.plan_steps.iter().filter(|s| s.done).count();
                            egui::CollapsingHeader::new(
                                RichText::new(format!(
                                    "Goal Plan ({done_cnt}/{} done)",
                                    gp.plan_steps.len()
                                ))
                                .small()
                                .strong()
                                .color(theme.accent),
                            )
                            .id_salt("live_goal_plan")
                            .default_open(false)
                            .show(ui, |ui| {
                                for step in &gp.plan_steps {
                                    let mark = if step.done { "[x]" } else { "[ ]" };
                                    let col = if step.done {
                                        theme.success
                                    } else {
                                        theme.text_primary
                                    };
                                    ui.label(
                                        RichText::new(format!("{mark} {}", step.title))
                                            .small()
                                            .color(col),
                                    );
                                }
                            });
                        });
                }
            }

            if !stream.thinking.is_empty() {
                ui.add_space(4.0);
                egui::Frame::new()
                    .fill(theme.thinking_bg)
                    .corner_radius(egui::CornerRadius::same(6))
                    .inner_margin(egui::Margin::same(6))
                    .show(ui, |ui| {
                        let chars = stream.thinking.chars().count();
                        egui::CollapsingHeader::new(
                            RichText::new(format!("Thinking (streaming, {chars} chars)"))
                                .small()
                                .strong()
                                .color(theme.accent),
                        )
                        .id_salt("live_thinking_trace")
                        .default_open(false)
                        .show(ui, |ui| {
                            ScrollArea::vertical()
                                .id_salt("live_thinking_scroll")
                                .max_height(180.0)
                                .stick_to_bottom(true)
                                .auto_shrink([false, true])
                                .show(ui, |ui| {
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(&stream.thinking)
                                                .small()
                                                .monospace()
                                                .color(theme.text_muted),
                                        )
                                        .selectable(true),
                                    );
                                });
                        });
                    });
            }

            if !stream.content.is_empty() {
                ui.add_space(4.0);
                render_markdown(ui, theme, &stream.content, "md_live_stream", actions);
            }

            if !stream.tool_cards.is_empty() {
                ui.add_space(4.0);
                let running_cnt = stream.tool_cards.iter().filter(|c| c.result.is_none()).count();
                let err_cnt = stream
                    .tool_cards
                    .iter()
                    .filter(|c| matches!(c.result, Some((false, _, _))))
                    .count();
                let status_label = if running_cnt > 0 {
                    format!("Background Activity ({} tools · running)", stream.tool_cards.len())
                } else if err_cnt > 0 {
                    format!(
                        "Background Activity ({} tools · {} failed)",
                        stream.tool_cards.len(),
                        err_cnt
                    )
                } else {
                    format!("Background Activity ({} tools · ok)", stream.tool_cards.len())
                };
                egui::Frame::new()
                    .fill(theme.bg_card_alt)
                    .stroke(Stroke::new(1.0_f32, theme.border))
                    .corner_radius(egui::CornerRadius::same(6))
                    .inner_margin(egui::Margin::same(6))
                    .show(ui, |ui| {
                        egui::CollapsingHeader::new(
                            RichText::new(status_label)
                                .small()
                                .strong()
                                .color(if err_cnt > 0 {
                                    theme.warning
                                } else {
                                    theme.text_muted
                                }),
                        )
                        .id_salt("live_bg_tools")
                        .default_open(false)
                        .show(ui, |ui| {
                            for (idx, card) in stream.tool_cards.iter().enumerate() {
                                ui.add_space(3.0);
                                render_tool_call_card(
                                    ui,
                                    theme,
                                    &card.tool_name,
                                    &card.arguments,
                                    &format!("live_tc_{idx}"),
                                    actions,
                                );
                                if let Some((success, output, decision)) = &card.result {
                                    egui::Frame::new()
                                        .fill(theme.tool_card_bg)
                                        .corner_radius(egui::CornerRadius::same(5))
                                        .inner_margin(egui::Margin::same(6))
                                        .show(ui, |ui| {
                                            let badge_label = match decision {
                                                Some(CommandDecision::AutoApproved) => "auto_approved",
                                                Some(CommandDecision::UserApproved) => "user_approved",
                                                Some(CommandDecision::UserEditedApproved) => "edited_approved",
                                                Some(CommandDecision::Rejected) => "rejected",
                                                Some(CommandDecision::BlockedCatastrophic) => "blocked_catastrophic",
                                                None => if *success { "ok" } else { "error" },
                                            };
                                            egui::CollapsingHeader::new(
                                                RichText::new(format!(
                                                    "Output ({}) [{}]",
                                                    card.tool_name, badge_label
                                                ))
                                                .small()
                                                .color(if *success {
                                                    theme.success
                                                } else {
                                                    theme.warning
                                                }),
                                            )
                                            .id_salt(format!("live_out_{idx}"))
                                            .default_open(false)
                                            .show(ui, |ui| {
                                                ui.add(
                                                    egui::Label::new(
                                                        RichText::new(output)
                                                            .small()
                                                            .monospace()
                                                            .color(theme.text_primary),
                                                    )
                                                    .selectable(true),
                                                );
                                            });
                                        });
                                }
                            }
                        });
                    });
            }
        });
}

fn is_tool_error_output(content: &str) -> bool {
    content.starts_with("Error")
        || content.starts_with("Rejected")
        || content.starts_with("Blocked")
        || content.starts_with("Cancelled")
        || content.starts_with("Execution paused")
}

fn is_background_step(msg: &Message) -> bool {
    msg.role == MessageRole::Tool
        || (msg.role == MessageRole::Assistant
            && msg.content.trim().is_empty()
            && msg.tool_calls_json.is_some())
}

fn summarize_tool_call(tool_name: &str, arguments: &Value) -> String {
    let preview_raw = match tool_name {
        "run_command" => arguments
            .get("command")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .lines()
            .next()
            .unwrap_or("")
            .trim()
            .to_string(),
        "read_file" | "write_file" | "edit_file" | "list_dir" => arguments
            .get("path")
            .and_then(|v| v.as_str())
            .unwrap_or(".")
            .to_string(),
        "search_knowledge" | "search_files" => arguments
            .get("query")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
        "manage_job" => {
            let act = arguments.get("action").and_then(|v| v.as_str()).unwrap_or("");
            let jid = arguments.get("job_id").and_then(|v| v.as_str()).unwrap_or("");
            if jid.is_empty() {
                act.to_string()
            } else {
                format!("{act} {jid}")
            }
        }
        _ => serde_json::to_string(arguments).unwrap_or_default(),
    };
    let clean = preview_raw.trim();
    if clean.is_empty() {
        return String::new();
    }
    let truncated: String = clean.chars().take(56).collect();
    if clean.chars().count() > 56 {
        format!("{truncated}...")
    } else {
        truncated
    }
}

fn render_background_step_group(
    ui: &mut Ui,
    theme: &AppTheme,
    msgs: &[Message],
    actions: &mut Vec<UiAction>,
) {
    let mut tool_calls_cnt = 0usize;
    let mut tool_err_cnt = 0usize;
    let mut has_thinking = false;
    for m in msgs {
        if m.role == MessageRole::Assistant {
            if m.thinking.as_deref().is_some_and(|t| !t.trim().is_empty()) {
                has_thinking = true;
            }
            if let Some(tc_json) = m.tool_calls_json.as_deref() {
                if let Ok(calls) = serde_json::from_str::<Vec<OllamaToolCall>>(tc_json) {
                    tool_calls_cnt += calls.len();
                }
            }
        } else if m.role == MessageRole::Tool && is_tool_error_output(&m.content) {
            tool_err_cnt += 1;
        }
    }

    let step_label = if tool_calls_cnt == 1 {
        "1 tool call".to_string()
    } else {
        format!("{tool_calls_cnt} tool calls")
    };
    let mut summary = format!("Background Activity ({step_label}");
    if has_thinking {
        summary.push_str(" + thinking");
    }
    if tool_err_cnt > 0 {
        summary.push_str(&format!(" · {tool_err_cnt} notice/err"));
    } else if tool_calls_cnt > 0 {
        summary.push_str(" · ok");
    }
    summary.push(')');

    let group_id = msgs.first().map(|m| m.id.as_str()).unwrap_or("group");
    egui::Frame::new()
        .fill(theme.bg_card_alt)
        .stroke(Stroke::new(
            1.0_f32,
            if tool_err_cnt > 0 {
                theme.warning.gamma_multiply(0.45)
            } else {
                theme.border
            },
        ))
        .corner_radius(egui::CornerRadius::same(6))
        .inner_margin(egui::Margin::symmetric(8, 5))
        .show(ui, |ui| {
            egui::CollapsingHeader::new(
                RichText::new(summary)
                    .small()
                    .strong()
                    .color(if tool_err_cnt > 0 {
                        theme.warning
                    } else {
                        theme.text_muted
                    }),
            )
            .id_salt(format!("bg_group_{group_id}"))
            .default_open(false)
            .show(ui, |ui| {
                for m in msgs {
                    ui.add_space(3.0);
                    render_persisted_message(ui, theme, m, None, &HashMap::new(), actions);
                }
            });
        });
}

fn render_tool_call_card(
    ui: &mut Ui,
    theme: &AppTheme,
    tool_name: &str,
    arguments: &Value,
    id_prefix: &str,
    actions: &mut Vec<UiAction>,
) {
    let summary = summarize_tool_call(tool_name, arguments);
    let header_title = if summary.is_empty() {
        format!("Tool: {tool_name}")
    } else {
        format!("Tool: {tool_name} — {summary}")
    };
    egui::Frame::new()
        .fill(theme.bg_card_alt)
        .stroke(Stroke::new(1.0_f32, theme.border))
        .corner_radius(egui::CornerRadius::same(6))
        .inner_margin(egui::Margin::same(6))
        .show(ui, |ui| {
            egui::CollapsingHeader::new(
                RichText::new(header_title)
                    .small()
                    .strong()
                    .color(theme.accent),
            )
            .id_salt(id_prefix)
            .default_open(false)
            .show(ui, |ui| {
                if tool_name == TOOL_RUN_COMMAND {
                    if let Some(cmd) = arguments.get("command").and_then(|v| v.as_str()) {
                        if ui
                            .small_button("Run in Interactive Terminal")
                            .on_hover_text("Dispatch this command to the interactive PTY pane")
                            .clicked()
                        {
                            actions.push(UiAction::RunInInteractiveTerminal(cmd.to_string()));
                        }
                        ui.add_space(3.0);
                    }
                }
                let pretty_args = serde_json::to_string_pretty(arguments)
                    .unwrap_or_else(|_| arguments.to_string());
                ui.add(
                    egui::Label::new(
                        RichText::new(pretty_args)
                            .small()
                            .monospace()
                            .color(theme.text_muted),
                    )
                    .selectable(true),
                );
            });
        });
}

fn render_turn_error_card(
    ui: &mut Ui,
    theme: &AppTheme,
    err: &str,
    turn_error: &mut Option<String>,
    can_retry: bool,
    actions: &mut Vec<UiAction>,
) {
    egui::Frame::new()
        .fill(theme.danger_soft)
        .stroke(Stroke::new(1.5_f32, theme.danger))
        .corner_radius(egui::CornerRadius::same(8))
        .inner_margin(egui::Margin::same(10))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                pill_badge(ui, "TURN ERROR", theme.danger, Color32::WHITE);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("Dismiss").clicked() {
                        *turn_error = None;
                    }
                    if can_retry
                        && ui
                            .small_button("Retry")
                            .on_hover_text("Continue from the last saved step")
                            .clicked()
                    {
                        actions.push(UiAction::RetryLastTurn);
                    }
                });
            });
            ui.add_space(4.0);
            ui.add(
                egui::Label::new(RichText::new(err).color(theme.danger).strong()).selectable(true),
            );
        });
}

fn render_blocked_card(
    ui: &mut Ui,
    theme: &AppTheme,
    reason: &str,
    blocked_notice: &mut Option<String>,
) {
    egui::Frame::new()
        .fill(theme.danger_soft)
        .stroke(Stroke::new(1.5_f32, theme.danger))
        .corner_radius(egui::CornerRadius::same(8))
        .inner_margin(egui::Margin::same(10))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                pill_badge(ui, "BLOCKED (Catastrophic Gate)", theme.danger, Color32::WHITE);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("Dismiss").clicked() {
                        *blocked_notice = None;
                    }
                });
            });
            ui.label(RichText::new(reason).color(theme.danger).strong());
        });
}

fn render_circuit_breaker_card(
    ui: &mut Ui,
    theme: &AppTheme,
    reason: &str,
    actions: &mut Vec<UiAction>,
) {
    egui::Frame::new()
        .fill(theme.warning_soft)
        .stroke(Stroke::new(1.5_f32, theme.warning))
        .corner_radius(egui::CornerRadius::same(8))
        .inner_margin(egui::Margin::same(10))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                pill_badge(ui, "TURBO CIRCUIT BREAKER", theme.warning, Color32::BLACK);
            });
            ui.add_space(4.0);
            ui.label(RichText::new(reason).strong().color(theme.text_primary));
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if ui.button("Continue Turbo (+10)").clicked() {
                    actions.push(UiAction::ContinueTurbo);
                }
                if ui.button("Switch to Review").clicked() {
                    actions.push(UiAction::SwitchToReviewFromBreaker);
                }
            });
        });
}

fn render_approval_card(
    ui: &mut Ui,
    theme: &AppTheme,
    approval: &mut PendingApprovalUi,
) -> Option<ApprovalResponse> {
    let mut result = None;

    egui::Frame::new()
        .fill(theme.bg_card)
        .stroke(Stroke::new(1.5_f32, theme.warning))
        .corner_radius(egui::CornerRadius::same(8))
        .inner_margin(egui::Margin::same(10))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                pill_badge(ui, "SAFETY APPROVAL", theme.warning_soft, theme.warning);
                pill_badge(ui, &approval.tool_name, theme.accent_soft, theme.accent);
                risk_badge(ui, theme, approval.risk);
            });

            ui.add_space(4.0);
            ui.label(RichText::new(&approval.reason).color(theme.text_muted));

            if approval.tool_name == TOOL_RUN_COMMAND {
                ui.add_space(4.0);
                ui.label(RichText::new("Command (editable before approval):").small().strong());
                ui.add(
                    egui::TextEdit::multiline(&mut approval.command_draft)
                        .font(egui::TextStyle::Monospace)
                        .desired_rows(2)
                        .desired_width(f32::INFINITY),
                );
            } else if approval.tool_name == TOOL_WRITE_FILE {
                if let Some(diff) = &approval.diff_preview {
                    ui.add_space(4.0);
                    ui.label(RichText::new("Write File Diff Preview:").small().strong());
                    ScrollArea::vertical()
                        .id_salt("approval_diff_scroll")
                        .max_height(110.0)
                        .show(ui, |ui| {
                            ui.add(
                                egui::Label::new(
                                    RichText::new(diff)
                                        .small()
                                        .monospace()
                                        .color(theme.text_primary),
                                )
                                .selectable(true),
                            );
                        });
                }
            } else {
                let pretty = serde_json::to_string_pretty(&approval.arguments)
                    .unwrap_or_else(|_| approval.arguments.to_string());
                ui.label(
                    RichText::new(pretty)
                        .small()
                        .monospace()
                        .color(theme.text_primary),
                );
            }

            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add(egui::Button::new(
                        RichText::new("Approve").strong().color(theme.success),
                    ))
                    .clicked()
                {
                    if approval.tool_name == TOOL_RUN_COMMAND
                        && approval.command_draft != approval.original_command
                    {
                        result = Some(ApprovalResponse::ApproveEdited(
                            approval.command_draft.clone(),
                        ));
                    } else {
                        result = Some(ApprovalResponse::Approve);
                    }
                }

                if approval.tool_name == TOOL_RUN_COMMAND
                    && ui
                        .button("Run in Interactive Terminal")
                        .on_hover_text("Dispatch command to the interactive PTY pane instead")
                        .clicked()
                {
                    result = Some(ApprovalResponse::SendToInteractivePty(
                        approval.command_draft.clone(),
                    ));
                }

                if ui
                    .add(egui::Button::new(
                        RichText::new("Reject").strong().color(theme.danger),
                    ))
                    .clicked()
                {
                    result = Some(ApprovalResponse::Reject(
                        approval.reject_reason_draft.trim().to_string(),
                    ));
                }

                ui.add(
                    egui::TextEdit::singleline(&mut approval.reject_reason_draft)
                        .desired_width(170.0)
                        .hint_text("Optional rejection note..."),
                );
            });
        });

    result
}

fn render_composer(ui: &mut Ui, view: &mut ChatPaneView<'_>, actions: &mut Vec<UiAction>) {
    let theme = view.theme;
    let vision_supported = view.show.is_some_and(|s| s.supports_vision());

    // Attached @knowledge badges & pending vision images
    let active_slugs = extract_at_slugs(view.composer_text);
    if !active_slugs.is_empty() || !view.pending_images.is_empty() {
        ui.horizontal_wrapped(|ui| {
            for slug in active_slugs {
                pill_badge(ui, &format!("@{slug}"), theme.accent_soft, theme.accent);
            }
            for (idx, img) in view.pending_images.iter().enumerate() {
                egui::Frame::new()
                    .fill(theme.bg_card_alt)
                    .stroke(Stroke::new(1.0_f32, theme.border))
                    .corner_radius(egui::CornerRadius::same(6))
                    .inner_margin(egui::Margin::symmetric(6, 3))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            if let Some(tex) = &img.texture {
                                let size = fit_thumb(
                                    img.processed.width as f32,
                                    img.processed.height as f32,
                                    32.0,
                                );
                                ui.image((tex.id(), size));
                            }
                            ui.label(
                                RichText::new(format!(
                                    "{} ({}x{})",
                                    img.original_name, img.processed.width, img.processed.height
                                ))
                                .small(),
                            );
                            if ui.small_button("×").clicked() {
                                actions.push(UiAction::RemovePendingImage(idx));
                            }
                        });
                    });
            }
        });
    }

    // Detect `@partial` trigger for @knowledge autocomplete
    let active_at_prefix = current_at_query(view.composer_text);
    let show_picker = *view.at_picker_open || active_at_prefix.is_some();
    if show_picker {
        let query = active_at_prefix.unwrap_or("").to_ascii_lowercase();
        let mut matches: Vec<&KnowledgeEntry> = view
            .scoped_knowledge
            .iter()
            .filter(|k| {
                k.enabled
                    && (query.is_empty()
                        || k.slug.to_ascii_lowercase().contains(&query)
                        || k.title.to_ascii_lowercase().contains(&query)
                        || k.tags.to_ascii_lowercase().contains(&query))
            })
            .collect();
        matches.sort_by(|a, b| {
            let a_od = matches!(a.mode, crate::storage::models::KnowledgeMode::OnDemand);
            let b_od = matches!(b.mode, crate::storage::models::KnowledgeMode::OnDemand);
            b_od.cmp(&a_od).then_with(|| a.slug.cmp(&b.slug))
        });
        matches.truncate(8);

        egui::Frame::new()
            .fill(theme.bg_card)
            .stroke(Stroke::new(1.0_f32, theme.accent))
            .corner_radius(egui::CornerRadius::same(6))
            .inner_margin(egui::Margin::same(6))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("@knowledge Picker").small().strong());
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Close").clicked() {
                            *view.at_picker_open = false;
                        }
                    });
                });
                if matches.is_empty() {
                    ui.label(
                        RichText::new("No matching scoped knowledge entries.")
                            .small()
                            .weak(),
                    );
                } else {
                    for entry in matches {
                        let mode_tag = match entry.mode {
                            crate::storage::models::KnowledgeMode::OnDemand => "on_demand",
                            crate::storage::models::KnowledgeMode::AlwaysOn => "always_on",
                        };
                        let label = format!(
                            "@{} — {} [{} | {}t]",
                            entry.slug, entry.title, mode_tag, entry.token_estimate
                        );
                        if ui.selectable_label(false, label).clicked() {
                            insert_at_slug(view.composer_text, &entry.slug);
                            *view.at_picker_open = false;
                        }
                    }
                }
            });
    }

    // Composer action row
    ui.horizontal_wrapped(|ui| {
        if ui
            .small_button("@knowledge")
            .on_hover_text("Insert an on_demand @knowledge entry")
            .clicked()
        {
            *view.at_picker_open = !*view.at_picker_open;
        }

        let attach_tooltip = if vision_supported {
            "Attach image for vision model (PNG/JPEG/WebP, resized & base64-encoded)"
        } else {
            "Active model lacks 'vision' capability"
        };
        if ui
            .add_enabled(vision_supported, egui::Button::new("Attach Image").small())
            .on_disabled_hover_text("Active model lacks 'vision' capability")
            .on_hover_text(attach_tooltip)
            .clicked()
        {
            actions.push(UiAction::PickVisionImage);
        }

        if ui
            .add_enabled(vision_supported, egui::Button::new("Image Path...").small())
            .on_disabled_hover_text("Active model lacks 'vision' capability")
            .on_hover_text("Manual image file path fallback (headless/no-portal)")
            .clicked()
        {
            *view.show_manual_image_input = !*view.show_manual_image_input;
        }

        let think_supported = view.show.map_or(true, |s| s.supports_thinking());
        ui.add_enabled_ui(think_supported, |ui| {
            let mut selected_think = view.think_choice;
            egui::ComboBox::from_id_salt("composer_think_combo")
                .selected_text(format!("Think: {}", selected_think.label()))
                .width(128.0)
                .show_ui(ui, |ui| {
                    for choice in [
                        ThinkChoice::ModelDefault,
                        ThinkChoice::True,
                        ThinkChoice::False,
                        ThinkChoice::Low,
                        ThinkChoice::Medium,
                        ThinkChoice::High,
                    ] {
                        if ui
                            .selectable_value(&mut selected_think, choice, choice.label())
                            .changed()
                        {
                            actions.push(UiAction::SetThinkChoice(choice));
                        }
                    }
                })
                .response
                .on_hover_text(
                    "Thinking mode sent on /api/chat (persists on active profile; Model Default lets Ollama decide)",
                )
                .on_disabled_hover_text("Active model lacks 'thinking' capability");
        });

        let mut tools_on = *view.tools_enabled;
        if ui
            .checkbox(&mut tools_on, "Tools")
            .on_hover_text("Include 5 OS/file/terminal tools in requests (uncheck for faster plain chat)")
            .changed()
        {
            actions.push(UiAction::ToggleToolsEnabled(tools_on));
        }

        let mut enter_sends = *view.enter_to_send;
        if ui
            .checkbox(&mut enter_sends, "Enter sends")
            .on_hover_text("When checked, Enter sends (Shift+Enter for newline). Ctrl+Enter always sends.")
            .changed()
        {
            actions.push(UiAction::ToggleEnterToSend(enter_sends));
        }

        let send_hint = if *view.enter_to_send {
            if vision_supported {
                "Drop images • Enter Send • Shift+Enter Newline • Esc Stop"
            } else {
                "Enter Send • Shift+Enter Newline • Esc Stop"
            }
        } else if vision_supported {
            "Drop images • Ctrl+Enter Send • Esc Stop"
        } else {
            "Ctrl+Enter Send • Esc Stop"
        };
        ui.label(RichText::new(send_hint).small().color(theme.text_muted));
    });

    // Manual image path fallback bar
    if *view.show_manual_image_input && vision_supported {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Path:").small());
            let edit = ui.add(
                egui::TextEdit::singleline(view.manual_image_path)
                    .desired_width(ui.available_width() - 120.0)
                    .hint_text("/path/to/screenshot.png"),
            );
            let submit = (edit.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)))
                || ui.small_button("Add Path").clicked();
            if submit && !view.manual_image_path.trim().is_empty() {
                let path = PathBuf::from(view.manual_image_path.trim());
                actions.push(UiAction::AddVisionImagePath(path));
                view.manual_image_path.clear();
            }
        });
    }

    // Scrollable multiline text box + Send / Stop buttons
    ui.horizontal(|ui| {
        let box_w = (ui.available_width() - 96.0).max(120.0);
        let inner_w = (box_w - 16.0).max(80.0);
        let frame_id = ui.make_persistent_id("composer_input_frame");
        let was_focused = ui.memory(|m| m.has_focus(frame_id));
        let edit = egui::Frame::new()
            .fill(theme.bg_input)
            .stroke(Stroke::new(
                1.0_f32,
                if was_focused {
                    theme.accent
                } else {
                    theme.border
                },
            ))
            .corner_radius(egui::CornerRadius::same(6))
            .inner_margin(egui::Margin::symmetric(6, 5))
            .show(ui, |ui| {
                ui.set_min_width(inner_w);
                ui.set_max_width(inner_w);
                ScrollArea::vertical()
                    .id_salt("composer_input_scroll")
                    .min_scrolled_height(72.0)
                    .max_height(135.0)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        ui.add(
                            egui::TextEdit::multiline(view.composer_text)
                                .id(frame_id)
                                .frame(false)
                                .desired_rows(4)
                                .desired_width(inner_w)
                                .hint_text(
                                    "Type a message, paste terminal context, or type @slug...",
                                ),
                        )
                    })
                    .inner
            })
            .inner;

        let ctrl_enter = edit.has_focus()
            && ui.input(|i| i.modifiers.ctrl && i.key_pressed(Key::Enter));
        let plain_enter = *view.enter_to_send
            && edit.has_focus()
            && ui.input(|i| {
                i.key_pressed(Key::Enter) && !i.modifiers.shift && !i.modifiers.ctrl && !i.modifiers.alt
            });
        let esc_pressed = ui.input(|i| i.key_pressed(Key::Escape));

        if esc_pressed && view.is_agent_running {
            actions.push(UiAction::CancelTurn);
        }

        ui.vertical(|ui| {
            let can_send = !view.is_agent_running
                && (!view.composer_text.trim().is_empty() || !view.pending_images.is_empty())
                && !view.active_model.trim().is_empty();

            if view.is_agent_running {
                if ui
                    .add_sized(
                        [84.0, 72.0],
                        egui::Button::new(RichText::new("Stop\n(Esc)").strong().color(theme.danger)),
                    )
                    .clicked()
                {
                    actions.push(UiAction::CancelTurn);
                }
            } else {
                let send_btn = ui.add_sized(
                    [84.0, 72.0],
                    egui::Button::new(RichText::new("Send").strong()),
                );
                if (send_btn.clicked() || ctrl_enter || plain_enter) && can_send {
                    actions.push(UiAction::SendMessage);
                }
            }
        });
    });
}

fn fit_thumb(w: f32, h: f32, max_side: f32) -> egui::Vec2 {
    if w <= 0.0 || h <= 0.0 {
        return egui::vec2(max_side, max_side);
    }
    let scale = (max_side / w.max(h)).min(1.0);
    egui::vec2((w * scale).max(16.0), (h * scale).max(16.0))
}

fn current_at_query(text: &str) -> Option<&str> {
    let last_at = text.rfind('@')?;
    // Ignore email-like tokens (`foo@bar`).
    if last_at > 0 {
        let prev = text.as_bytes()[last_at - 1];
        if prev.is_ascii_alphanumeric() || prev == b'_' || prev == b'.' || prev == b'-' {
            return None;
        }
    }
    let tail = &text[last_at + 1..];
    if tail
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        Some(tail)
    } else {
        None
    }
}

fn insert_at_slug(text: &mut String, slug: &str) {
    if let Some(last_at) = text.rfind('@') {
        let tail = &text[last_at + 1..];
        let is_active_token = tail
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
        if is_active_token {
            text.truncate(last_at);
            text.push('@');
            text.push_str(slug);
            text.push(' ');
            return;
        }
    }
    if !text.is_empty() && !text.ends_with(char::is_whitespace) {
        text.push(' ');
    }
    text.push('@');
    text.push_str(slug);
    text.push(' ');
}
