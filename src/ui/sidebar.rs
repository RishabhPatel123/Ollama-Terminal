use egui::{RichText, ScrollArea, Ui};

use crate::storage::models::{KnowledgeEntry, Thread};
use crate::ui::theme::{pill_badge, AppTheme};
use crate::ui::UiAction;

pub struct SidebarView<'a> {
    pub theme: &'a AppTheme,
    pub threads: &'a [Thread],
    pub active_thread_id: &'a str,
    pub renaming_thread_id: &'a mut Option<String>,
    pub rename_thread_draft: &'a mut String,
    pub always_on_entries: &'a [KnowledgeEntry],
    pub always_on_total_tokens: i64,
    pub is_agent_running: bool,
}

pub(crate) fn render(ui: &mut Ui, view: SidebarView<'_>, actions: &mut Vec<UiAction>) {
    let theme = view.theme;

    ui.vertical(|ui| {
        // Header + [+ New Thread]
        ui.horizontal(|ui| {
            ui.heading(RichText::new("Threads").size(15.0).strong());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .add_enabled(!view.is_agent_running, egui::Button::new("+ New Thread"))
                    .on_hover_text("Start a new persisted thread under active profile")
                    .clicked()
                {
                    actions.push(UiAction::NewThread);
                }
            });
        });

        ui.separator();

        // Persisted threads list (upper half)
        let threads_height = (ui.available_height() * 0.55).max(120.0);
        ScrollArea::vertical()
            .id_salt("sidebar_threads_scroll")
            .max_height(threads_height)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if view.threads.is_empty() {
                    ui.label(RichText::new("No threads yet.").weak().italics());
                }
                for thread in view.threads {
                    let is_active = thread.id == view.active_thread_id;
                    let is_renaming = view
                        .renaming_thread_id
                        .as_deref()
                        .is_some_and(|id| id == thread.id);

                    if is_renaming {
                        let mut commit = false;
                        let mut cancel = false;
                        ui.horizontal(|ui| {
                            let edit = ui.add(
                                egui::TextEdit::singleline(view.rename_thread_draft)
                                    .desired_width(ui.available_width() - 56.0),
                            );
                            if edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                                commit = true;
                            }
                            if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                                cancel = true;
                            }
                            if ui.small_button("OK").clicked() {
                                commit = true;
                            }
                            if ui.small_button("X").clicked() {
                                cancel = true;
                            }
                        });
                        if commit {
                            let new_title = view.rename_thread_draft.trim().to_string();
                            if !new_title.is_empty() {
                                actions.push(UiAction::RenameThread(thread.id.clone(), new_title));
                            }
                            *view.renaming_thread_id = None;
                        } else if cancel {
                            *view.renaming_thread_id = None;
                        }
                    } else {
                        let frame_fill = if is_active {
                            theme.accent_soft
                        } else {
                            egui::Color32::TRANSPARENT
                        };
                        egui::Frame::new()
                            .fill(frame_fill)
                            .corner_radius(egui::CornerRadius::same(5))
                            .inner_margin(egui::Margin::symmetric(6, 4))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    let title_text = if is_active {
                                        RichText::new(&thread.title).strong().color(theme.accent)
                                    } else {
                                        RichText::new(&thread.title).color(theme.text_primary)
                                    };
                                    let avail_title_w = (ui.available_width() - 78.0).max(60.0);
                                    let resp = ui.add_sized(
                                        [avail_title_w, 22.0],
                                        egui::Button::new(title_text)
                                            .selected(is_active)
                                            .truncate(),
                                    );
                                    if resp.clicked() && !is_active && !view.is_agent_running {
                                        actions.push(UiAction::SelectThread(thread.id.clone()));
                                    }
                                    if resp.double_clicked() {
                                        *view.renaming_thread_id = Some(thread.id.clone());
                                        *view.rename_thread_draft = thread.title.clone();
                                    }

                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            let can_del = view.threads.len() > 1 && !view.is_agent_running;
                                            if ui
                                                .add_enabled(can_del, egui::Button::new("×").small())
                                                .on_hover_text("Delete thread")
                                                .clicked()
                                            {
                                                actions.push(UiAction::DeleteThread(thread.id.clone()));
                                            }
                                            if ui
                                                .small_button("Edit")
                                                .on_hover_text("Rename thread")
                                                .clicked()
                                            {
                                                *view.renaming_thread_id = Some(thread.id.clone());
                                                *view.rename_thread_draft = thread.title.clone();
                                            }
                                        },
                                    );
                                });
                            });
                    }
                }
            });

        ui.separator();

        // Always-On Rules quick-toggle list with live per-entry & total token meter
        ui.horizontal(|ui| {
            ui.heading(RichText::new("Always-On Rules").size(14.0).strong());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                pill_badge(
                    ui,
                    &format!("{} tok", view.always_on_total_tokens),
                    theme.accent_soft,
                    theme.accent,
                );
            });
        });
        ui.label(
            RichText::new("Scoped to Global, Active Profile & current OS")
                .small()
                .color(theme.text_muted),
        );

        ScrollArea::vertical()
            .id_salt("sidebar_rules_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if view.always_on_entries.is_empty() {
                    ui.label(
                        RichText::new("No always-on rules in current scope. Add via [Rules].")
                            .small()
                            .weak()
                            .italics(),
                    );
                } else {
                    for entry in view.always_on_entries {
                        ui.horizontal(|ui| {
                            let mut enabled = entry.enabled;
                            if ui.checkbox(&mut enabled, "").changed() {
                                actions.push(UiAction::ToggleKnowledgeEnabled(
                                    entry.id.clone(),
                                    enabled,
                                ));
                            }
                            let label = format!("@{}", entry.slug);
                            let txt = if entry.enabled {
                                RichText::new(&label).strong().color(theme.text_primary)
                            } else {
                                RichText::new(&label).color(theme.text_muted).strikethrough()
                            };
                            ui.label(txt).on_hover_ui(|ui| {
                                ui.strong(&entry.title);
                                ui.label(format!("Scope: {} | {} tok", entry.scope, entry.token_estimate));
                                ui.separator();
                                ui.label(&entry.content);
                            });

                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    ui.label(
                                        RichText::new(format!("({}t)", entry.token_estimate))
                                            .small()
                                            .monospace()
                                            .color(theme.text_muted),
                                    );
                                },
                            );
                        });
                    }
                }
            });
    });
}
