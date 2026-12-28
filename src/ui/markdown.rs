use egui::text::LayoutJob;
use egui::{Color32, CornerRadius, FontId, RichText, ScrollArea, Stroke, TextFormat, Ui};

use crate::ui::theme::{pill_badge, AppTheme};
use crate::ui::UiAction;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MdLink {
    pub label: String,
    pub url: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MdBlock {
    Heading {
        level: u8,
        text: String,
    },
    Paragraph(String),
    CodeBlock {
        lang: String,
        code: String,
    },
    Table {
        headers: Vec<String>,
        rows: Vec<Vec<String>>,
    },
    ListItem {
        ordered: bool,
        index: usize,
        depth: usize,
        text: String,
    },
    Blockquote(String),
    HorizontalRule,
}

/// Render GFM Markdown (`headings`, `code blocks` with Copy/Run buttons, `tables`,
/// `lists`, `blockquotes`, `horizontal rules`, and inline `bold`/`italic`/`code`/`links`).
pub(crate) fn render_markdown(
    ui: &mut Ui,
    theme: &AppTheme,
    input: &str,
    id_prefix: &str,
    actions: &mut Vec<UiAction>,
) {
    let blocks = parse_markdown(input);
    if blocks.is_empty() {
        return;
    }

    ui.push_id(id_prefix, |ui| {
        ui.spacing_mut().item_spacing.y = 5.0;
        let len = blocks.len();
        for (idx, block) in blocks.into_iter().enumerate() {
            match block {
                MdBlock::Heading { level, text } => {
                    let size = match level {
                        1 => 18.5,
                        2 => 16.0,
                        3 => 14.5,
                        4 => 13.5,
                        _ => 13.0,
                    };
                    if idx > 0 {
                        ui.add_space(4.0);
                    }
                    let color = if level <= 2 {
                        theme.accent
                    } else {
                        theme.text_primary
                    };
                    let (job, links) = build_inline_job(&text, theme, size, color, true, false);
                    ui.add(egui::Label::new(job).selectable(true));
                    render_link_pills(ui, theme, &links);
                }

                MdBlock::Paragraph(text) => {
                    let (job, links) =
                        build_inline_job(&text, theme, 13.5, theme.text_primary, false, false);
                    ui.add(egui::Label::new(job).selectable(true));
                    render_link_pills(ui, theme, &links);
                }

                MdBlock::HorizontalRule => {
                    ui.add_space(2.0);
                    ui.separator();
                    ui.add_space(2.0);
                }

                MdBlock::Blockquote(text) => {
                    egui::Frame::new()
                        .fill(theme.bg_card_alt)
                        .stroke(Stroke::new(1.0_f32, theme.border))
                        .corner_radius(CornerRadius::same(5))
                        .inner_margin(egui::Margin::symmetric(10, 6))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                let (bar_rect, _) = ui.allocate_exact_size(
                                    egui::vec2(3.0, 18.0),
                                    egui::Sense::hover(),
                                );
                                ui.painter().rect_filled(bar_rect, 1.5, theme.accent);
                                ui.vertical(|ui| {
                                    let (job, links) = build_inline_job(
                                        &text,
                                        theme,
                                        13.0,
                                        theme.text_muted,
                                        false,
                                        true,
                                    );
                                    ui.add(egui::Label::new(job).selectable(true));
                                    render_link_pills(ui, theme, &links);
                                });
                            });
                        });
                }

                MdBlock::ListItem {
                    ordered,
                    index,
                    depth,
                    text,
                } => {
                    let indent_px = (depth.min(4) as f32) * 14.0;
                    let marker = if ordered {
                        format!("{index}.")
                    } else if depth % 2 == 1 {
                        "o".to_string()
                    } else {
                        "-".to_string()
                    };
                    ui.horizontal(|ui| {
                        if indent_px > 0.0 {
                            ui.add_space(indent_px);
                        }
                        ui.label(
                            RichText::new(marker)
                                .strong()
                                .color(theme.accent),
                        );
                        ui.vertical(|ui| {
                            let (job, links) = build_inline_job(
                                &text,
                                theme,
                                13.5,
                                theme.text_primary,
                                false,
                                false,
                            );
                            ui.add(egui::Label::new(job).selectable(true));
                            render_link_pills(ui, theme, &links);
                        });
                    });
                }

                MdBlock::CodeBlock { lang, code } => {
                    render_code_block(ui, theme, &lang, &code, idx, actions);
                }

                MdBlock::Table { headers, rows } => {
                    render_table(ui, theme, &headers, &rows, idx);
                }
            }
            if idx + 1 < len {
                ui.add_space(1.0);
            }
        }
    });
}

fn render_link_pills(ui: &mut Ui, theme: &AppTheme, links: &[MdLink]) {
    if links.is_empty() {
        return;
    }
    ui.horizontal_wrapped(|ui| {
        for link in links {
            ui.hyperlink_to(
                RichText::new(&link.label).small().color(theme.accent),
                &link.url,
            );
        }
    });
}

fn is_shell_language(lang: &str) -> bool {
    matches!(
        lang.trim().to_ascii_lowercase().as_str(),
        "bash" | "sh" | "zsh" | "shell" | "powershell" | "ps1" | "pwsh" | "cmd" | "bat"
    )
}

fn render_code_block(
    ui: &mut Ui,
    theme: &AppTheme,
    lang: &str,
    code: &str,
    idx: usize,
    actions: &mut Vec<UiAction>,
) {
    let display_lang = if lang.trim().is_empty() {
        "code"
    } else {
        lang.trim()
    };

    egui::Frame::new()
        .fill(theme.bg_input)
        .stroke(Stroke::new(1.0_f32, theme.border))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(egui::Margin::same(8))
        .show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                pill_badge(ui, display_lang, theme.bg_card_alt, theme.text_muted);

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui
                        .small_button("Copy")
                        .on_hover_text("Copy code block to clipboard")
                        .clicked()
                    {
                        actions.push(UiAction::CopyToClipboard(code.to_string()));
                    }

                    if is_shell_language(lang) && !code.trim().is_empty() {
                        if ui
                            .small_button("Run in Terminal")
                            .on_hover_text("Send this command block to the interactive PTY pane")
                            .clicked()
                        {
                            let normalized = code
                                .lines()
                                .map(str::trim_end)
                                .filter(|l| !l.trim().is_empty() && !l.trim_start().starts_with('#'))
                                .collect::<Vec<_>>()
                                .join(" && ");
                            let cmd = if normalized.is_empty() {
                                code.trim().to_string()
                            } else {
                                normalized
                            };
                            actions.push(UiAction::RunInInteractiveTerminal(cmd));
                        }
                    }
                });
            });

            ui.separator();

            ScrollArea::horizontal()
                .id_salt(format!("md_code_{idx}"))
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    ui.add(
                        egui::Label::new(
                            RichText::new(code)
                                .monospace()
                                .size(12.5)
                                .color(theme.text_primary),
                        )
                        .selectable(true),
                    );
                });
        });
}

fn render_table(
    ui: &mut Ui,
    theme: &AppTheme,
    headers: &[String],
    rows: &[Vec<String>],
    idx: usize,
) {
    let cols = headers.len().max(1);
    egui::Frame::new()
        .fill(theme.bg_card_alt)
        .stroke(Stroke::new(1.0_f32, theme.border))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(egui::Margin::same(6))
        .show(ui, |ui| {
            ScrollArea::horizontal()
                .id_salt(format!("md_table_{idx}"))
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    egui::Grid::new(format!("md_table_grid_{idx}"))
                        .num_columns(cols)
                        .striped(true)
                        .spacing([14.0, 6.0])
                        .show(ui, |ui| {
                            for h in headers {
                                let (job, _) = build_inline_job(
                                    h,
                                    theme,
                                    13.0,
                                    theme.accent,
                                    true,
                                    false,
                                );
                                ui.add(egui::Label::new(job).selectable(true));
                            }
                            ui.end_row();

                            for row in rows {
                                for c in 0..cols {
                                    let cell = row.get(c).map(String::as_str).unwrap_or("");
                                    let (job, _) = build_inline_job(
                                        cell,
                                        theme,
                                        12.5,
                                        theme.text_primary,
                                        false,
                                        false,
                                    );
                                    ui.add(egui::Label::new(job).selectable(true));
                                }
                                ui.end_row();
                            }
                        });
                });
        });
}

/// Parse GFM Markdown text into structured blocks (safe for incomplete streaming fences).
pub fn parse_markdown(input: &str) -> Vec<MdBlock> {
    let normalized = input.replace("\r\n", "\n").replace('\r', "\n");
    let lines: Vec<&str> = normalized.split('\n').collect();
    let mut blocks = Vec::new();
    let mut i = 0usize;

    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();

        if trimmed.is_empty() {
            i += 1;
            continue;
        }

        // 1. Fenced code block (``` or ~~~)
        if let Some((fence_ch, fence_len, lang)) = parse_fence_open(line) {
            i += 1;
            let mut code_lines = Vec::new();
            while i < lines.len() {
                if is_fence_close(lines[i], fence_ch, fence_len) {
                    i += 1;
                    break;
                }
                code_lines.push(lines[i]);
                i += 1;
            }
            blocks.push(MdBlock::CodeBlock {
                lang,
                code: code_lines.join("\n"),
            });
            continue;
        }

        // 2. ATX Heading
        if let Some((level, text)) = parse_heading(line) {
            blocks.push(MdBlock::Heading { level, text });
            i += 1;
            continue;
        }

        // 3. Horizontal Rule
        if is_horizontal_rule(trimmed) {
            blocks.push(MdBlock::HorizontalRule);
            i += 1;
            continue;
        }

        // 4. GFM Table (header row + separator row)
        if i + 1 < lines.len() && trimmed.contains('|') && is_table_separator(lines[i + 1]) {
            let headers = split_table_row(line);
            i += 2;
            let mut rows = Vec::new();
            while i < lines.len() {
                let row_trimmed = lines[i].trim();
                if row_trimmed.is_empty()
                    || !row_trimmed.contains('|')
                    || parse_fence_open(lines[i]).is_some()
                {
                    break;
                }
                rows.push(split_table_row(lines[i]));
                i += 1;
            }
            blocks.push(MdBlock::Table { headers, rows });
            continue;
        }

        // 5. Blockquote
        if trimmed.starts_with('>') {
            let mut quote_lines = Vec::new();
            while i < lines.len() {
                let q = lines[i].trim_start();
                if let Some(rest) = q.strip_prefix('>') {
                    quote_lines.push(rest.strip_prefix(' ').unwrap_or(rest));
                    i += 1;
                } else {
                    break;
                }
            }
            blocks.push(MdBlock::Blockquote(quote_lines.join("\n")));
            continue;
        }

        // 6. List Item (unordered or ordered)
        if let Some((ordered, index, depth, text)) = parse_list_item(line) {
            let mut item_text = text.to_string();
            i += 1;
            // Absorb indented continuation lines
            while i < lines.len() {
                let next = lines[i];
                let next_trimmed = next.trim();
                if next_trimmed.is_empty()
                    || parse_fence_open(next).is_some()
                    || parse_heading(next).is_some()
                    || is_horizontal_rule(next_trimmed)
                    || next_trimmed.starts_with('>')
                    || parse_list_item(next).is_some()
                {
                    break;
                }
                if next.starts_with("  ") || next.starts_with('\t') {
                    item_text.push(' ');
                    item_text.push_str(next_trimmed);
                    i += 1;
                } else {
                    break;
                }
            }
            blocks.push(MdBlock::ListItem {
                ordered,
                index,
                depth,
                text: item_text,
            });
            continue;
        }

        // 7. Paragraph
        let mut para_lines: Vec<&str> = vec![trimmed];
        i += 1;
        while i < lines.len() {
            let next = lines[i];
            let next_trimmed = next.trim();
            if next_trimmed.is_empty()
                || parse_fence_open(next).is_some()
                || parse_heading(next).is_some()
                || is_horizontal_rule(next_trimmed)
                || next_trimmed.starts_with('>')
                || parse_list_item(next).is_some()
                || (i + 1 < lines.len()
                    && next_trimmed.contains('|')
                    && is_table_separator(lines[i + 1]))
            {
                break;
            }
            para_lines.push(next_trimmed);
            i += 1;
        }
        blocks.push(MdBlock::Paragraph(para_lines.join("\n")));
    }

    blocks
}

fn parse_fence_open(line: &str) -> Option<(char, usize, String)> {
    let trimmed = line.trim_start_matches(' ');
    let leading_spaces = line.len() - trimmed.len();
    if leading_spaces > 3 {
        return None;
    }
    let first = trimmed.chars().next()?;
    if first != '`' && first != '~' {
        return None;
    }
    let fence_len = trimmed.chars().take_while(|&c| c == first).count();
    if fence_len < 3 {
        return None;
    }
    let rest = trimmed[fence_len..].trim();
    if first == '`' && rest.contains('`') {
        return None;
    }
    let lang = rest.split_whitespace().next().unwrap_or("").to_string();
    Some((first, fence_len, lang))
}

fn is_fence_close(line: &str, fence_ch: char, min_len: usize) -> bool {
    let trimmed = line.trim_start_matches(' ');
    if line.len() - trimmed.len() > 3 {
        return false;
    }
    let count = trimmed.chars().take_while(|&c| c == fence_ch).count();
    count >= min_len && trimmed[count..].trim().is_empty()
}

fn parse_heading(line: &str) -> Option<(u8, String)> {
    let trimmed = line.trim_start_matches(' ');
    if line.len() - trimmed.len() > 3 {
        return None;
    }
    let hashes = trimmed.chars().take_while(|&c| c == '#').count();
    if hashes == 0 || hashes > 6 {
        return None;
    }
    let after = &trimmed[hashes..];
    if !after.starts_with(' ') && !after.starts_with('\t') {
        return None;
    }
    let clean = after.trim().trim_end_matches('#').trim_end().to_string();
    Some((hashes as u8, clean))
}

fn is_horizontal_rule(trimmed: &str) -> bool {
    let compact: String = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
    if compact.len() < 3 {
        return false;
    }
    let first = compact.chars().next().unwrap();
    (first == '-' || first == '*' || first == '_') && compact.chars().all(|c| c == first)
}

fn is_table_separator(line: &str) -> bool {
    let trimmed = line.trim();
    if !trimmed.contains('|') || !trimmed.contains('-') {
        return false;
    }
    let inner = trimmed.trim_matches('|');
    let cells: Vec<&str> = inner.split('|').collect();
    if cells.is_empty() {
        return false;
    }
    cells.iter().all(|c| {
        let s = c.trim();
        let core = s.trim_start_matches(':').trim_end_matches(':');
        !core.is_empty() && core.chars().all(|ch| ch == '-')
    })
}

fn split_table_row(line: &str) -> Vec<String> {
    let mut trimmed = line.trim();
    if let Some(rest) = trimmed.strip_prefix('|') {
        trimmed = rest;
    }
    if let Some(rest) = trimmed.strip_suffix('|') {
        trimmed = rest;
    }
    let mut cells = Vec::new();
    let mut cur = String::new();
    let mut chars = trimmed.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' && chars.peek() == Some(&'|') {
            cur.push('|');
            chars.next();
        } else if c == '|' {
            cells.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(c);
        }
    }
    cells.push(cur.trim().to_string());
    cells
}

fn parse_list_item(line: &str) -> Option<(bool, usize, usize, &str)> {
    let indent_spaces = line
        .chars()
        .take_while(|&c| c == ' ' || c == '\t')
        .map(|c| if c == '\t' { 2 } else { 1 })
        .sum::<usize>();
    let trimmed = line.trim_start();
    let depth = indent_spaces / 2;

    if let Some(rest) = trimmed
        .strip_prefix("- ")
        .or_else(|| trimmed.strip_prefix("* "))
        .or_else(|| trimmed.strip_prefix("+ "))
    {
        return Some((false, 0, depth, rest.trim_start()));
    }

    let digit_bytes = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digit_bytes > 0 && digit_bytes <= 4 {
        let after_digits = &trimmed[digit_bytes..];
        if let Some(rest) = after_digits
            .strip_prefix(". ")
            .or_else(|| after_digits.strip_prefix(") "))
        {
            if let Ok(num) = trimmed[..digit_bytes].parse::<usize>() {
                return Some((true, num, depth, rest.trim_start()));
            }
        }
    }

    None
}

fn build_inline_job(
    text: &str,
    theme: &AppTheme,
    font_size: f32,
    base_color: Color32,
    base_bold: bool,
    base_italics: bool,
) -> (LayoutJob, Vec<MdLink>) {
    let mut job = LayoutJob::default();
    let mut links = Vec::new();
    let mut buf = String::new();
    let mut i = 0usize;
    let mut bold = base_bold;
    let mut italics = base_italics;
    let mut strike = false;

    let flush = |job: &mut LayoutJob,
                 buf: &mut String,
                 bold: bool,
                 italics: bool,
                 strike: bool| {
        if buf.is_empty() {
            return;
        }
        let mut fmt = TextFormat {
            font_id: FontId::proportional(if bold && !base_bold {
                font_size + 0.3
            } else {
                font_size
            }),
            color: if bold && !base_bold && base_color == theme.text_primary {
                theme.text_primary
            } else {
                base_color
            },
            italics,
            strikethrough: if strike {
                Stroke::new(1.0_f32, base_color)
            } else {
                Stroke::NONE
            },
            ..Default::default()
        };
        if bold && !base_bold {
            // Boost brightness slightly for strong spans inside dark/light themes
            fmt.color = if theme.mode == crate::ui::theme::ThemeMode::Dark {
                Color32::from_rgb(248, 250, 255)
            } else {
                Color32::from_rgb(15, 20, 28)
            };
        }
        job.append(buf, 0.0, fmt);
        buf.clear();
    };

    while i < text.len() {
        let rest = &text[i..];

        // Escape sequence (\*, \`, \[, etc.)
        if rest.starts_with('\\') && rest.len() > 1 {
            if let Some(next_ch) = rest[1..].chars().next() {
                if "\\`*_{}[]()#+-.!~|".contains(next_ch) {
                    buf.push(next_ch);
                    i += 1 + next_ch.len_utf8();
                    continue;
                }
            }
        }

        // Inline code span (`...` or ``...``)
        if rest.starts_with('`') {
            let tick_count = rest.bytes().take_while(|&b| b == b'`').count();
            let after_open = &rest[tick_count..];
            let delim = "`".repeat(tick_count);
            if let Some(close_rel) = after_open.find(&delim) {
                flush(&mut job, &mut buf, bold, italics, strike);
                let code_str = after_open[..close_rel].trim();
                job.append(
                    code_str,
                    0.0,
                    TextFormat {
                        font_id: FontId::monospace((font_size - 0.8).max(11.0)),
                        color: theme.accent,
                        background: theme.bg_card_alt,
                        ..Default::default()
                    },
                );
                i += tick_count + close_rel + tick_count;
                continue;
            }
        }

        // Markdown link: [label](https://...)
        if rest.starts_with('[') {
            if let Some(close_bracket) = rest.find("](") {
                let after_paren = &rest[close_bracket + 2..];
                if let Some(close_paren) = after_paren.find(')') {
                    let label = &rest[1..close_bracket];
                    let url = after_paren[..close_paren].trim();
                    if url.starts_with("http://") || url.starts_with("https://") {
                        flush(&mut job, &mut buf, bold, italics, strike);
                        job.append(
                            label,
                            0.0,
                            TextFormat {
                                font_id: FontId::proportional(font_size),
                                color: theme.accent,
                                underline: Stroke::new(1.0_f32, theme.accent),
                                ..Default::default()
                            },
                        );
                        if !links.iter().any(|l: &MdLink| l.url == url) {
                            links.push(MdLink {
                                label: label.to_string(),
                                url: url.to_string(),
                            });
                        }
                        i += close_bracket + 2 + close_paren + 1;
                        continue;
                    }
                }
            }
        }

        // Strikethrough: ~~...~~
        if rest.starts_with("~~") && (strike || rest[2..].contains("~~")) {
            flush(&mut job, &mut buf, bold, italics, strike);
            strike = !strike;
            i += 2;
            continue;
        }

        // Bold + Italic: *** or ___
        if (rest.starts_with("***") && ((bold && italics) || rest[3..].contains("***")))
            || (rest.starts_with("___") && ((bold && italics) || rest[3..].contains("___")))
        {
            flush(&mut job, &mut buf, bold, italics, strike);
            bold = !bold;
            italics = !italics;
            i += 3;
            continue;
        }

        // Bold: ** or __
        if (rest.starts_with("**") && (bold || rest[2..].contains("**")))
            || (rest.starts_with("__") && (bold || rest[2..].contains("__")))
        {
            flush(&mut job, &mut buf, bold, italics, strike);
            bold = !bold;
            i += 2;
            continue;
        }

        // Italic: * or _ (avoid breaking snake_case words)
        if rest.starts_with('*') && !rest.starts_with("**") {
            let line_end = rest[1..].find('\n').unwrap_or(rest.len() - 1);
            if italics || rest[1..1 + line_end].contains('*') {
                flush(&mut job, &mut buf, bold, italics, strike);
                italics = !italics;
                i += 1;
                continue;
            }
        } else if rest.starts_with('_') && !rest.starts_with("__") {
            let prev_alnum = i > 0
                && text[..i]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_alphanumeric());
            let next_space = rest[1..].chars().next().is_none_or(char::is_whitespace);
            if !prev_alnum && !next_space && (italics || rest[1..].contains('_')) {
                flush(&mut job, &mut buf, bold, italics, strike);
                italics = !italics;
                i += 1;
                continue;
            }
        }

        let ch = rest.chars().next().unwrap();
        buf.push(ch);
        i += ch.len_utf8();
    }

    flush(&mut job, &mut buf, bold, italics, strike);
    (job, links)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::theme::ThemeMode;

    #[test]
    fn parses_headings_rules_lists_quotes_tables_and_code_blocks() {
        let md = "\
## Title Here

---

> A quoted line

- Item one
- Item two
1. First step
2. Second step

| Col A | Col B |
| :--- | ---: |
| **x** | `y` |

```bash
echo hello
```
";
        let blocks = parse_markdown(md);
        assert!(matches!(&blocks[0], MdBlock::Heading { level: 2, text } if text == "Title Here"));
        assert!(matches!(&blocks[1], MdBlock::HorizontalRule));
        assert!(matches!(&blocks[2], MdBlock::Blockquote(q) if q == "A quoted line"));
        assert!(matches!(&blocks[3], MdBlock::ListItem { ordered: false, text, .. } if text == "Item one"));
        assert!(matches!(&blocks[4], MdBlock::ListItem { ordered: false, text, .. } if text == "Item two"));
        assert!(matches!(&blocks[5], MdBlock::ListItem { ordered: true, index: 1, text, .. } if text == "First step"));
        assert!(matches!(&blocks[6], MdBlock::ListItem { ordered: true, index: 2, text, .. } if text == "Second step"));
        assert!(matches!(&blocks[7], MdBlock::Table { headers, rows } if headers == &["Col A", "Col B"] && rows.len() == 1));
        assert!(matches!(&blocks[8], MdBlock::CodeBlock { lang, code } if lang == "bash" && code == "echo hello"));
    }

    #[test]
    fn handles_unclosed_streaming_fence_and_utf8_safely() {
        let md = "## 🚀 Ready\n\n```python\nprint('hi 👋')\n";
        let blocks = parse_markdown(md);
        assert_eq!(blocks.len(), 2);
        assert!(matches!(&blocks[0], MdBlock::Heading { level: 2, text } if text.contains("Ready")));
        assert!(matches!(&blocks[1], MdBlock::CodeBlock { lang, code } if lang == "python" && code.contains("👋")));

        let theme = AppTheme::from_mode(ThemeMode::Dark);
        let (job, links) = build_inline_job(
            "Check **bold**, *italic*, `cmd_name`, ~~old~~, and [Docs](https://example.com) 🚀",
            &theme,
            13.5,
            theme.text_primary,
            false,
            false,
        );
        assert!(job.text.contains("bold"));
        assert!(job.text.contains("cmd_name"));
        assert_eq!(links.len(), 1);
        assert_eq!(links[0].url, "https://example.com");
    }
}
