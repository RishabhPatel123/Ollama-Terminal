use alacritty_terminal::grid::Scroll;
use alacritty_terminal::index::{Column, Point, Side};
use alacritty_terminal::selection::{Selection, SelectionType};
use alacritty_terminal::term::cell::Flags;
use alacritty_terminal::term::{point_to_viewport, viewport_to_point, TermMode};
use alacritty_terminal::vte::ansi::{ClearMode, CursorShape, Handler};
use egui::{Align2, Color32, FontId, Key, Modifiers, Pos2, Rect, RichText, Sense, Stroke, Ui};

use crate::exec::{InteractivePty, PtyStatus};
use crate::ui::theme::{pill_badge, resolve_terminal_color, AppTheme};
use crate::ui::UiAction;

pub struct TerminalPaneState {
    pub font_size: f32,
    pub last_grid_size: Option<(u16, u16)>,
    pub request_focus: bool,
}

impl Default for TerminalPaneState {
    fn default() -> Self {
        Self {
            font_size: 13.5,
            last_grid_size: None,
            request_focus: false,
        }
    }
}

pub struct TerminalPaneView<'a> {
    pub theme: &'a AppTheme,
    pub pty: Option<&'a InteractivePty>,
    pub pty_error: Option<&'a str>,
    pub shell_label: &'a str,
    pub state: &'a mut TerminalPaneState,
}

pub(crate) fn render(ui: &mut Ui, view: TerminalPaneView<'_>, actions: &mut Vec<UiAction>) {
    let theme = view.theme;

    // Toolbar
    ui.horizontal_wrapped(|ui| {
        pill_badge(
            ui,
            &format!("Shell: {}", view.shell_label),
            theme.accent_soft,
            theme.accent,
        );

        let status = view.pty.map(|p| p.status());
        match status {
            Some(PtyStatus::Running) => {
                pill_badge(ui, "Running", theme.success_soft, theme.success);
            }
            Some(PtyStatus::Exited(Some(code))) => {
                pill_badge(
                    ui,
                    &format!("Exited ({code})"),
                    theme.danger_soft,
                    theme.danger,
                );
            }
            Some(PtyStatus::Exited(None)) => {
                pill_badge(ui, "Exited", theme.danger_soft, theme.danger);
            }
            None => {
                pill_badge(ui, "Unavailable", theme.danger_soft, theme.danger);
            }
        }

        if ui
            .small_button("Restart")
            .on_hover_text("Terminate current PTY and spawn a fresh shell")
            .clicked()
        {
            actions.push(UiAction::RestartPty);
        }

        if ui
            .small_button("A-")
            .on_hover_text("Decrease terminal font size")
            .clicked()
        {
            view.state.font_size = (view.state.font_size - 1.0).max(10.0);
        }
        if ui
            .small_button("A+")
            .on_hover_text("Increase terminal font size")
            .clicked()
        {
            view.state.font_size = (view.state.font_size + 1.0).min(22.0);
        }

        if let Some(pty) = view.pty {
            if ui
                .small_button("Clear")
                .on_hover_text("Clear scrollback and redraw prompt")
                .clicked()
            {
                {
                    let mut term = pty.term().lock();
                    term.clear_screen(ClearMode::Saved);
                    term.selection = None;
                }
                if pty.status() == PtyStatus::Running {
                    let _ = pty.write_input(b"\x0c");
                }
            }

            ui.separator();

            if ui
                .small_button("Tail 30")
                .on_hover_text("Copy last 30 scrubbed lines into chat composer")
                .clicked()
            {
                actions.push(UiAction::SendTerminalTailToChat(30));
            }
            if ui
                .small_button("Tail 80")
                .on_hover_text("Copy last 80 scrubbed lines into chat composer")
                .clicked()
            {
                actions.push(UiAction::SendTerminalTailToChat(80));
            }

            let selected_text = {
                let term = pty.term().lock();
                term.selection_to_string()
                    .filter(|s| !s.trim().is_empty())
            };

            if ui
                .add_enabled(
                    selected_text.is_some(),
                    egui::Button::new("Send Selection").small(),
                )
                .on_hover_text("Copy selected terminal text (secret-scrubbed) into chat composer")
                .clicked()
            {
                if let Some(sel) = selected_text.clone() {
                    actions.push(UiAction::SendTerminalSelectionToChat(sel));
                }
            }

            ui.separator();

            if ui
                .add_enabled(selected_text.is_some(), egui::Button::new("Copy").small())
                .on_hover_text("Copy selection to clipboard (Ctrl+Shift+C)")
                .clicked()
            {
                if let Some(sel) = selected_text {
                    actions.push(UiAction::CopyToClipboard(sel));
                }
            }

            if ui
                .add_enabled(
                    pty.status() == PtyStatus::Running,
                    egui::Button::new("Paste").small(),
                )
                .on_hover_text("Paste clipboard into PTY (Ctrl+Shift+V)")
                .clicked()
            {
                actions.push(UiAction::PasteFromClipboardToPty);
            }
        }
    });

    ui.separator();

    let Some(pty) = view.pty else {
        egui::Frame::new()
            .fill(theme.term_bg)
            .stroke(Stroke::new(1.0_f32, theme.border))
            .corner_radius(egui::CornerRadius::same(6))
            .inner_margin(egui::Margin::same(12))
            .show(ui, |ui| {
                ui.label(
                    RichText::new(
                        view.pty_error
                            .unwrap_or("Interactive PTY could not be initialized."),
                    )
                    .color(theme.danger),
                );
                if ui.button("Retry PTY Spawn").clicked() {
                    actions.push(UiAction::RestartPty);
                }
            });
        return;
    };

    // Terminal Grid Canvas
    let available = ui.available_size();
    let canvas_size = egui::vec2(available.x.max(120.0), available.y.max(100.0));
    let (rect, response) = ui.allocate_exact_size(canvas_size, Sense::click_and_drag());
    let widget_id = response.id;

    if view.state.request_focus {
        view.state.request_focus = false;
        ui.memory_mut(|m| m.request_focus(widget_id));
    }

    let font_id = FontId::monospace(view.state.font_size);
    let (char_width, line_height) = ui.fonts(|f| {
        let cw = f.glyph_width(&font_id, 'M').max(6.0);
        let lh = f.row_height(&font_id).max(12.0);
        (cw, lh)
    });

    let pad = 6.0;
    let inner_rect = rect.shrink(pad);
    let cols = ((inner_rect.width() / char_width).floor() as i32).max(2) as u16;
    let rows = ((inner_rect.height() / line_height).floor() as i32).max(1) as u16;

    if view.state.last_grid_size != Some((rows, cols)) {
        view.state.last_grid_size = Some((rows, cols));
        let _ = pty.resize(rows, cols);
    }

    // Mouse focus & click-and-drag selection
    if response.clicked() || response.drag_started() {
        ui.memory_mut(|m| m.request_focus(widget_id));
    }
    if response.secondary_clicked() && pty.status() == PtyStatus::Running {
        ui.memory_mut(|m| m.request_focus(widget_id));
        actions.push(UiAction::PasteFromClipboardToPty);
    }

    let pointer_to_grid_pos = |pos: Pos2| -> (usize, usize, Side) {
        let rel_x = (pos.x - inner_rect.left()).max(0.0);
        let rel_y = (pos.y - inner_rect.top()).max(0.0);
        let col_f = rel_x / char_width;
        let col = (col_f.floor() as usize).min((cols as usize).saturating_sub(1));
        let row = ((rel_y / line_height).floor() as usize).min((rows as usize).saturating_sub(1));
        let frac = col_f - col_f.floor();
        let side = if frac < 0.5 { Side::Left } else { Side::Right };
        (row, col, side)
    };

    if response.drag_started() {
        if let Some(pos) = response.interact_pointer_pos() {
            let (row, col, side) = pointer_to_grid_pos(pos);
            let mut term = pty.term().lock();
            let offset = term.grid().display_offset();
            let pt = viewport_to_point(offset, Point::new(row, Column(col)));
            term.selection = Some(Selection::new(SelectionType::Simple, pt, side));
        }
    } else if response.dragged() {
        if let Some(pos) = response.interact_pointer_pos() {
            let (row, col, side) = pointer_to_grid_pos(pos);
            let mut term = pty.term().lock();
            let offset = term.grid().display_offset();
            let pt = viewport_to_point(offset, Point::new(row, Column(col)));
            if let Some(sel) = term.selection.as_mut() {
                sel.update(pt, side);
            }
        }
    } else if response.clicked() {
        let mut term = pty.term().lock();
        term.selection = None;
    }

    // Mouse wheel scrollback
    if response.hovered() {
        let scroll_y = ui.input(|i| i.raw_scroll_delta.y);
        if scroll_y.abs() > 0.1 {
            let delta_lines = (scroll_y / line_height).round() as i32;
            let delta_lines = if delta_lines == 0 {
                if scroll_y > 0.0 {
                    3
                } else {
                    -3
                }
            } else {
                delta_lines
            };
            let mut term = pty.term().lock();
            term.scroll_display(Scroll::Delta(delta_lines));
        }
    }

    // Keyboard input handling when focused
    let has_focus = ui.memory(|m| m.has_focus(widget_id));
    if has_focus {
        let mut bytes_to_send: Vec<u8> = Vec::new();
        let (app_cursor, bracketed_paste, active_selection) = {
            let term = pty.term().lock();
            let mode = *term.mode();
            (
                mode.contains(TermMode::APP_CURSOR),
                mode.contains(TermMode::BRACKETED_PASTE),
                term.selection_to_string().filter(|s| !s.is_empty()),
            )
        };

        let events = ui.input(|i| i.events.clone());
        let mut clear_scrollback_offset = false;

        for ev in events {
            match ev {
                egui::Event::Copy => {
                    if let Some(sel) = &active_selection {
                        actions.push(UiAction::CopyToClipboard(sel.clone()));
                    }
                }
                egui::Event::Paste(text) => {
                    if pty.status() == PtyStatus::Running && !text.is_empty() {
                        if bracketed_paste {
                            bytes_to_send.extend_from_slice(b"\x1b[200~");
                            bytes_to_send.extend_from_slice(text.as_bytes());
                            bytes_to_send.extend_from_slice(b"\x1b[201~");
                        } else {
                            bytes_to_send.extend_from_slice(text.as_bytes());
                        }
                        clear_scrollback_offset = true;
                    }
                }
                egui::Event::Text(text) => {
                    // Only emit raw text when ctrl/command/alt aren't acting as shortcuts.
                    let mods = ui.input(|i| i.modifiers);
                    if !mods.ctrl && !mods.command && !mods.alt && pty.status() == PtyStatus::Running {
                        bytes_to_send.extend_from_slice(text.as_bytes());
                        clear_scrollback_offset = true;
                    }
                }
                egui::Event::Key {
                    key,
                    pressed: true,
                    modifiers,
                    ..
                } => {
                    // Ctrl+Shift+C or Ctrl+C (when selection exists) -> Copy
                    if modifiers.ctrl && modifiers.shift && key == Key::C {
                        if let Some(sel) = &active_selection {
                            actions.push(UiAction::CopyToClipboard(sel.clone()));
                        }
                        continue;
                    }
                    if modifiers.ctrl && !modifiers.shift && key == Key::C {
                        if let Some(sel) = &active_selection {
                            actions.push(UiAction::CopyToClipboard(sel.clone()));
                            continue;
                        }
                    }
                    // Ctrl+Shift+V -> Paste
                    if modifiers.ctrl && modifiers.shift && key == Key::V {
                        if pty.status() == PtyStatus::Running {
                            actions.push(UiAction::PasteFromClipboardToPty);
                        }
                        continue;
                    }

                    if pty.status() == PtyStatus::Running {
                        if let Some(seq) = translate_key(key, modifiers, app_cursor) {
                            bytes_to_send.extend_from_slice(&seq);
                            clear_scrollback_offset = true;
                        }
                    }
                }
                _ => {}
            }
        }

        if clear_scrollback_offset {
            let mut term = pty.term().lock();
            term.scroll_display(Scroll::Bottom);
        }
        if !bytes_to_send.is_empty() {
            let _ = pty.write_input(&bytes_to_send);
        }
    }

    // Paint background & border
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 6.0, theme.term_bg);
    let border_stroke = if has_focus {
        Stroke::new(1.5_f32, theme.accent)
    } else {
        Stroke::new(1.0_f32, theme.border)
    };
    painter.rect_stroke(rect, 6.0, border_stroke, egui::StrokeKind::Inside);

    // Render cells + selection + cursor
    {
        let term = pty.term().lock();
        let content = term.renderable_content();
        let display_offset = content.display_offset;
        let term_colors = content.colors;
        let cursor = content.cursor;
        let selection = content.selection;

        // First pass: cell backgrounds & selection highlights, second pass: glyphs & decorations.
        // We collect glyphs in a temporary vec so backgrounds never overdraw glyphs.
        struct GlyphDraw {
            pos: Pos2,
            ch: char,
            fg: Color32,
            bold: bool,
            italic: bool,
            underline: bool,
            strikeout: bool,
            wide: bool,
        }
        let mut glyphs: Vec<GlyphDraw> = Vec::with_capacity((rows as usize) * (cols as usize));

        for indexed in content.display_iter {
            let Some(vp) = point_to_viewport(display_offset, indexed.point) else {
                continue;
            };
            if vp.line >= rows as usize || vp.column.0 >= cols as usize {
                continue;
            }

            let cell = indexed.cell;
            let flags = cell.flags;

            let x = inner_rect.left() + vp.column.0 as f32 * char_width;
            let y = inner_rect.top() + vp.line as f32 * line_height;
            let is_wide = flags.contains(Flags::WIDE_CHAR);
            let cell_w = if is_wide { char_width * 2.0 } else { char_width };
            let cell_rect = Rect::from_min_size(Pos2::new(x, y), egui::vec2(cell_w, line_height));

            let mut fg = resolve_terminal_color(cell.fg, term_colors, theme, true);
            let mut bg = resolve_terminal_color(cell.bg, term_colors, theme, false);

            if flags.contains(Flags::INVERSE) {
                std::mem::swap(&mut fg, &mut bg);
            }
            if flags.contains(Flags::DIM) {
                fg = fg.gamma_multiply(0.7);
            }
            let is_bold = flags.contains(Flags::BOLD);
            if is_bold {
                // Brighten standard ANSI colors when bold is set
                if let alacritty_terminal::vte::ansi::Color::Named(named) = cell.fg {
                    use alacritty_terminal::vte::ansi::NamedColor;
                    let bright = match named {
                        NamedColor::Black => Some(NamedColor::BrightBlack),
                        NamedColor::Red => Some(NamedColor::BrightRed),
                        NamedColor::Green => Some(NamedColor::BrightGreen),
                        NamedColor::Yellow => Some(NamedColor::BrightYellow),
                        NamedColor::Blue => Some(NamedColor::BrightBlue),
                        NamedColor::Magenta => Some(NamedColor::BrightMagenta),
                        NamedColor::Cyan => Some(NamedColor::BrightCyan),
                        NamedColor::White => Some(NamedColor::BrightWhite),
                        _ => None,
                    };
                    if let Some(b) = bright {
                        fg = resolve_terminal_color(
                            alacritty_terminal::vte::ansi::Color::Named(b),
                            term_colors,
                            theme,
                            true,
                        );
                    }
                }
            }

            let is_selected = selection
                .as_ref()
                .is_some_and(|sel| sel.contains_cell(&indexed, indexed.point, cursor.shape));

            if is_selected {
                painter.rect_filled(cell_rect, 0.0, theme.term_selection);
            } else if bg != theme.term_bg {
                painter.rect_filled(cell_rect, 0.0, bg);
            }

            if !flags.intersects(Flags::WIDE_CHAR_SPACER | Flags::LEADING_WIDE_CHAR_SPACER)
                && !flags.contains(Flags::HIDDEN)
                && (cell.c != ' '
                    || flags.contains(Flags::UNDERLINE)
                    || flags.contains(Flags::STRIKEOUT))
            {
                glyphs.push(GlyphDraw {
                    pos: Pos2::new(x, y),
                    ch: cell.c,
                    fg,
                    bold: is_bold,
                    italic: flags.contains(Flags::ITALIC),
                    underline: flags.contains(Flags::UNDERLINE),
                    strikeout: flags.contains(Flags::STRIKEOUT),
                    wide: is_wide,
                });
            }
        }

        let mut char_buf = [0u8; 4];
        for g in glyphs {
            if g.ch != ' ' {
                let s: &str = g.ch.encode_utf8(&mut char_buf);
                if g.italic {
                    let mut job = egui::text::LayoutJob::default();
                    job.append(
                        s,
                        0.0,
                        egui::TextFormat {
                            font_id: font_id.clone(),
                            color: g.fg,
                            italics: true,
                            ..Default::default()
                        },
                    );
                    let galley = ui.fonts(|f| f.layout_job(job));
                    painter.galley(g.pos, galley, g.fg);
                } else {
                    painter.text(g.pos, Align2::LEFT_TOP, s, font_id.clone(), g.fg);
                    if g.bold {
                        painter.text(
                            Pos2::new(g.pos.x + 0.6, g.pos.y),
                            Align2::LEFT_TOP,
                            s,
                            font_id.clone(),
                            g.fg,
                        );
                    }
                }
            }
            let w = if g.wide { char_width * 2.0 } else { char_width };
            if g.underline {
                let uy = g.pos.y + line_height - 1.5;
                painter.line_segment(
                    [Pos2::new(g.pos.x, uy), Pos2::new(g.pos.x + w, uy)],
                    Stroke::new(1.0_f32, g.fg),
                );
            }
            if g.strikeout {
                let sy = g.pos.y + line_height * 0.5;
                painter.line_segment(
                    [Pos2::new(g.pos.x, sy), Pos2::new(g.pos.x + w, sy)],
                    Stroke::new(1.0_f32, g.fg),
                );
            }
        }

        // Draw cursor
        if cursor.shape != CursorShape::Hidden {
            if let Some(cp) = point_to_viewport(display_offset, cursor.point) {
                if cp.line < rows as usize && cp.column.0 < cols as usize {
                    let cx = inner_rect.left() + cp.column.0 as f32 * char_width;
                    let cy = inner_rect.top() + cp.line as f32 * line_height;
                    let cursor_rect =
                        Rect::from_min_size(Pos2::new(cx, cy), egui::vec2(char_width, line_height));
                    let cursor_color = theme.term_cursor;

                    if !has_focus {
                        painter.rect_stroke(
                            cursor_rect,
                            0.0,
                            Stroke::new(1.0_f32, cursor_color),
                            egui::StrokeKind::Inside,
                        );
                    } else {
                        match cursor.shape {
                            CursorShape::Block => {
                                painter.rect_filled(
                                    cursor_rect,
                                    0.0,
                                    cursor_color.gamma_multiply(0.55),
                                );
                                painter.rect_stroke(
                                    cursor_rect,
                                    0.0,
                                    Stroke::new(1.0_f32, cursor_color),
                                    egui::StrokeKind::Inside,
                                );
                            }
                            CursorShape::HollowBlock => {
                                painter.rect_stroke(
                                    cursor_rect,
                                    0.0,
                                    Stroke::new(1.2_f32, cursor_color),
                                    egui::StrokeKind::Inside,
                                );
                            }
                            CursorShape::Underline => {
                                let ur = Rect::from_min_size(
                                    Pos2::new(cx, cy + line_height - 2.5),
                                    egui::vec2(char_width, 2.5),
                                );
                                painter.rect_filled(ur, 0.0, cursor_color);
                            }
                            CursorShape::Beam => {
                                let br = Rect::from_min_size(
                                    Pos2::new(cx, cy),
                                    egui::vec2(2.0, line_height),
                                );
                                painter.rect_filled(br, 0.0, cursor_color);
                            }
                            CursorShape::Hidden => {}
                        }
                    }
                }
            }
        }
    }
}

fn translate_key(key: Key, mods: Modifiers, app_cursor: bool) -> Option<Vec<u8>> {
    // Ctrl+A..Z control codes
    if mods.ctrl && !mods.alt {
        if let Some(ctrl_byte) = ctrl_letter_byte(key) {
            return Some(vec![ctrl_byte]);
        }
    }

    let mod_param = xterm_modifier_param(mods);

    let seq: Vec<u8> = match key {
        Key::Enter => b"\r".to_vec(),
        Key::Tab => {
            if mods.shift {
                b"\x1b[Z".to_vec()
            } else {
                b"\t".to_vec()
            }
        }
        Key::Backspace => {
            if mods.ctrl {
                b"\x08".to_vec()
            } else if mods.alt {
                b"\x1b\x7f".to_vec()
            } else {
                b"\x7f".to_vec()
            }
        }
        Key::Escape => b"\x1b".to_vec(),
        Key::ArrowUp => arrow_seq(b'A', mod_param, app_cursor),
        Key::ArrowDown => arrow_seq(b'B', mod_param, app_cursor),
        Key::ArrowRight => arrow_seq(b'C', mod_param, app_cursor),
        Key::ArrowLeft => arrow_seq(b'D', mod_param, app_cursor),
        Key::Home => {
            if mod_param > 1 {
                format!("\x1b[1;{mod_param}H").into_bytes()
            } else if app_cursor {
                b"\x1bOH".to_vec()
            } else {
                b"\x1b[H".to_vec()
            }
        }
        Key::End => {
            if mod_param > 1 {
                format!("\x1b[1;{mod_param}F").into_bytes()
            } else if app_cursor {
                b"\x1bOF".to_vec()
            } else {
                b"\x1b[F".to_vec()
            }
        }
        Key::Insert => tilde_seq(2, mod_param),
        Key::Delete => tilde_seq(3, mod_param),
        Key::PageUp => tilde_seq(5, mod_param),
        Key::PageDown => tilde_seq(6, mod_param),
        Key::F1 => fn_ss3_or_csi(b'P', mod_param),
        Key::F2 => fn_ss3_or_csi(b'Q', mod_param),
        Key::F3 => fn_ss3_or_csi(b'R', mod_param),
        Key::F4 => fn_ss3_or_csi(b'S', mod_param),
        Key::F5 => tilde_seq(15, mod_param),
        Key::F6 => tilde_seq(17, mod_param),
        Key::F7 => tilde_seq(18, mod_param),
        Key::F8 => tilde_seq(19, mod_param),
        Key::F9 => tilde_seq(20, mod_param),
        Key::F10 => tilde_seq(21, mod_param),
        Key::F11 => tilde_seq(23, mod_param),
        Key::F12 => tilde_seq(24, mod_param),
        _ => return None,
    };

    Some(seq)
}

fn ctrl_letter_byte(key: Key) -> Option<u8> {
    let idx = match key {
        Key::A => 1,
        Key::B => 2,
        Key::C => 3,
        Key::D => 4,
        Key::E => 5,
        Key::F => 6,
        Key::G => 7,
        Key::H => 8,
        Key::I => 9,
        Key::J => 10,
        Key::K => 11,
        Key::L => 12,
        Key::M => 13,
        Key::N => 14,
        Key::O => 15,
        Key::P => 16,
        Key::Q => 17,
        Key::R => 18,
        Key::S => 19,
        Key::T => 20,
        Key::U => 21,
        Key::V => 22,
        Key::W => 23,
        Key::X => 24,
        Key::Y => 25,
        Key::Z => 26,
        Key::OpenBracket => 27,
        Key::Backslash => 28,
        Key::CloseBracket => 29,
        _ => return None,
    };
    Some(idx)
}

fn xterm_modifier_param(mods: Modifiers) -> u8 {
    let mut m = 1u8;
    if mods.shift {
        m += 1;
    }
    if mods.alt {
        m += 2;
    }
    if mods.ctrl {
        m += 4;
    }
    m
}

fn arrow_seq(dir: u8, mod_param: u8, app_cursor: bool) -> Vec<u8> {
    if mod_param > 1 {
        format!("\x1b[1;{mod_param}{}", dir as char).into_bytes()
    } else if app_cursor {
        vec![0x1b, b'O', dir]
    } else {
        vec![0x1b, b'[', dir]
    }
}

fn tilde_seq(code: u8, mod_param: u8) -> Vec<u8> {
    if mod_param > 1 {
        format!("\x1b[{code};{mod_param}~").into_bytes()
    } else {
        format!("\x1b[{code}~").into_bytes()
    }
}

fn fn_ss3_or_csi(final_ch: u8, mod_param: u8) -> Vec<u8> {
    if mod_param > 1 {
        format!("\x1b[1;{mod_param}{}", final_ch as char).into_bytes()
    } else {
        vec![0x1b, b'O', final_ch]
    }
}
