use alacritty_terminal::term::color::Colors as TermColors;
use alacritty_terminal::vte::ansi::{Color as AnsiColor, NamedColor};
use egui::{Color32, CornerRadius, FontFamily, RichText, Stroke, Style, Ui, Visuals};

use crate::safety::RiskTier;

/// Supported UI themes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThemeMode {
    #[default]
    Dark,
    Light,
}

impl ThemeMode {
    pub fn toggle(self) -> Self {
        match self {
            Self::Dark => Self::Light,
            Self::Light => Self::Dark,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Dark => "Dark",
            Self::Light => "Light",
        }
    }
}

/// Color tokens for the native `egui` UI and terminal grid.
#[derive(Debug, Clone, Copy)]
pub struct AppTheme {
    pub mode: ThemeMode,
    pub bg_canvas: Color32,
    pub bg_panel: Color32,
    pub bg_card: Color32,
    pub bg_card_alt: Color32,
    pub bg_input: Color32,
    pub border: Color32,
    pub text_primary: Color32,
    pub text_muted: Color32,
    pub accent: Color32,
    pub accent_soft: Color32,
    pub success: Color32,
    pub success_soft: Color32,
    pub warning: Color32,
    pub warning_soft: Color32,
    pub danger: Color32,
    pub danger_soft: Color32,
    pub user_card_bg: Color32,
    pub assistant_card_bg: Color32,
    pub tool_card_bg: Color32,
    pub thinking_bg: Color32,
    pub term_bg: Color32,
    pub term_fg: Color32,
    pub term_cursor: Color32,
    pub term_selection: Color32,
}

impl AppTheme {
    pub const fn from_mode(mode: ThemeMode) -> Self {
        match mode {
            ThemeMode::Dark => Self {
                mode,
                bg_canvas: Color32::from_rgb(17, 19, 24),
                bg_panel: Color32::from_rgb(23, 26, 33),
                bg_card: Color32::from_rgb(30, 34, 43),
                bg_card_alt: Color32::from_rgb(36, 41, 52),
                bg_input: Color32::from_rgb(20, 22, 28),
                border: Color32::from_rgb(54, 61, 76),
                text_primary: Color32::from_rgb(230, 234, 240),
                text_muted: Color32::from_rgb(148, 157, 173),
                accent: Color32::from_rgb(97, 175, 239),
                accent_soft: Color32::from_rgb(32, 56, 82),
                success: Color32::from_rgb(122, 201, 129),
                success_soft: Color32::from_rgb(30, 62, 38),
                warning: Color32::from_rgb(235, 191, 95),
                warning_soft: Color32::from_rgb(71, 55, 24),
                danger: Color32::from_rgb(235, 102, 114),
                danger_soft: Color32::from_rgb(78, 28, 35),
                user_card_bg: Color32::from_rgb(29, 43, 62),
                assistant_card_bg: Color32::from_rgb(28, 32, 41),
                tool_card_bg: Color32::from_rgb(25, 29, 37),
                thinking_bg: Color32::from_rgb(34, 31, 48),
                term_bg: Color32::from_rgb(16, 18, 23),
                term_fg: Color32::from_rgb(224, 228, 235),
                term_cursor: Color32::from_rgb(97, 175, 239),
                term_selection: Color32::from_rgba_premultiplied(70, 125, 195, 110),
            },
            ThemeMode::Light => Self {
                mode,
                bg_canvas: Color32::from_rgb(244, 246, 250),
                bg_panel: Color32::from_rgb(236, 240, 246),
                bg_card: Color32::from_rgb(255, 255, 255),
                bg_card_alt: Color32::from_rgb(246, 248, 252),
                bg_input: Color32::from_rgb(255, 255, 255),
                border: Color32::from_rgb(203, 211, 224),
                text_primary: Color32::from_rgb(28, 34, 44),
                text_muted: Color32::from_rgb(96, 107, 125),
                accent: Color32::from_rgb(27, 112, 204),
                accent_soft: Color32::from_rgb(219, 234, 252),
                success: Color32::from_rgb(29, 132, 65),
                success_soft: Color32::from_rgb(219, 245, 227),
                warning: Color32::from_rgb(168, 104, 8),
                warning_soft: Color32::from_rgb(254, 241, 210),
                danger: Color32::from_rgb(196, 43, 59),
                danger_soft: Color32::from_rgb(253, 226, 229),
                user_card_bg: Color32::from_rgb(231, 241, 255),
                assistant_card_bg: Color32::from_rgb(255, 255, 255),
                tool_card_bg: Color32::from_rgb(245, 247, 251),
                thinking_bg: Color32::from_rgb(243, 239, 252),
                term_bg: Color32::from_rgb(20, 22, 27),
                term_fg: Color32::from_rgb(224, 228, 235),
                term_cursor: Color32::from_rgb(97, 175, 239),
                term_selection: Color32::from_rgba_premultiplied(70, 125, 195, 110),
            },
        }
    }
}

/// Configure default fonts (loading optional OS symbol fallback fonts if present) and apply `ThemeMode`.
pub fn configure_fonts_and_style(ctx: &egui::Context, mode: ThemeMode) {
    let mut fonts = egui::FontDefinitions::default();

    let fallback_candidates: &[(&str, &str)] = &[
        #[cfg(target_os = "windows")]
        ("win_segoe_symbol", r"C:\Windows\Fonts\seguisym.ttf"),
        #[cfg(target_os = "windows")]
        ("win_segoe_emoji", r"C:\Windows\Fonts\seguiemj.ttf"),
        #[cfg(target_os = "linux")]
        ("linux_dejavu", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        #[cfg(target_os = "linux")]
        (
            "linux_noto_symbols2",
            "/usr/share/fonts/truetype/noto/NotoSansSymbols2-Regular.ttf",
        ),
        #[cfg(target_os = "linux")]
        (
            "linux_noto_symbols",
            "/usr/share/fonts/truetype/noto/NotoSansSymbols-Regular.ttf",
        ),
    ];

    for (name, path) in fallback_candidates {
        if let Ok(bytes) = std::fs::read(path) {
            fonts
                .font_data
                .insert((*name).to_string(), std::sync::Arc::new(egui::FontData::from_owned(bytes)));
            if let Some(list) = fonts.families.get_mut(&FontFamily::Proportional) {
                list.push((*name).to_string());
            }
            if let Some(list) = fonts.families.get_mut(&FontFamily::Monospace) {
                list.push((*name).to_string());
            }
        }
    }

    if fonts.families.contains_key(&FontFamily::Monospace) {
        ctx.set_fonts(fonts);
    }
    apply_theme(ctx, mode);
}

/// Apply `ThemeMode` visuals and spacing to `egui::Context`.
pub fn apply_theme(ctx: &egui::Context, mode: ThemeMode) {
    let theme = AppTheme::from_mode(mode);
    let mut style: Style = (*ctx.style()).clone();
    let mut visuals = match mode {
        ThemeMode::Dark => Visuals::dark(),
        ThemeMode::Light => Visuals::light(),
    };

    visuals.window_fill = theme.bg_panel;
    visuals.panel_fill = theme.bg_panel;
    visuals.extreme_bg_color = theme.bg_input;
    visuals.faint_bg_color = theme.bg_card_alt;
    visuals.code_bg_color = theme.bg_card;
    visuals.window_stroke = Stroke::new(1.0_f32, theme.border);
    visuals.widgets.noninteractive.bg_fill = theme.bg_card;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, theme.border);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, theme.text_primary);
    visuals.widgets.inactive.bg_fill = theme.bg_card_alt;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, theme.border);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, theme.text_primary);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, theme.accent);
    visuals.widgets.active.bg_stroke = Stroke::new(1.2_f32, theme.accent);
    visuals.selection.bg_fill = theme.accent_soft;
    visuals.selection.stroke = Stroke::new(1.0_f32, theme.accent);

    let radius = CornerRadius::same(5);
    visuals.window_corner_radius = CornerRadius::same(8);
    visuals.widgets.noninteractive.corner_radius = radius;
    visuals.widgets.inactive.corner_radius = radius;
    visuals.widgets.hovered.corner_radius = radius;
    visuals.widgets.active.corner_radius = radius;

    style.visuals = visuals;
    style.spacing.item_spacing = egui::vec2(6.0, 6.0);
    style.spacing.button_padding = egui::vec2(8.0, 4.0);
    ctx.set_style(style);
}

/// Render a compact pill badge with custom background and foreground colors.
pub fn pill_badge(ui: &mut Ui, label: &str, bg: Color32, fg: Color32) {
    egui::Frame::new()
        .fill(bg)
        .stroke(Stroke::new(1.0_f32, fg.gamma_multiply(0.35)))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(egui::Margin::symmetric(7, 2))
        .show(ui, |ui| {
            ui.label(RichText::new(label).small().strong().color(fg));
        });
}

/// Render a model capability badge (active vs inactive).
pub fn capability_badge(ui: &mut Ui, theme: &AppTheme, name: &str, supported: bool) {
    if supported {
        pill_badge(ui, name, theme.accent_soft, theme.accent);
    } else {
        pill_badge(ui, &format!("no-{name}"), theme.bg_card_alt, theme.text_muted);
    }
}

/// Render a safety risk tier badge.
pub fn risk_badge(ui: &mut Ui, theme: &AppTheme, risk: RiskTier) {
    let (label, bg, fg) = match risk {
        RiskTier::ReadOnly => ("READ-ONLY", theme.success_soft, theme.success),
        RiskTier::Mutating => ("MUTATING", theme.warning_soft, theme.warning),
        RiskTier::Escalate => ("ESCALATE", theme.danger_soft, theme.danger),
        RiskTier::Catastrophic => ("CATASTROPHIC", theme.danger, Color32::WHITE),
    };
    pill_badge(ui, label, bg, fg);
}

/// Resolve an `alacritty_terminal` ANSI/256/RGB color to an `egui::Color32`.
pub fn resolve_terminal_color(
    color: AnsiColor,
    term_colors: &TermColors,
    theme: &AppTheme,
    is_fg: bool,
) -> Color32 {
    match color {
        AnsiColor::Spec(rgb) => Color32::from_rgb(rgb.r, rgb.g, rgb.b),
        AnsiColor::Indexed(idx) => {
            if let Some(rgb) = term_colors[idx as usize] {
                Color32::from_rgb(rgb.r, rgb.g, rgb.b)
            } else {
                xterm_256_color(idx, theme, is_fg)
            }
        }
        AnsiColor::Named(named) => {
            if let Some(rgb) = term_colors[named] {
                Color32::from_rgb(rgb.r, rgb.g, rgb.b)
            } else {
                named_terminal_color(named, theme, is_fg)
            }
        }
    }
}

fn named_terminal_color(named: NamedColor, theme: &AppTheme, is_fg: bool) -> Color32 {
    match named {
        NamedColor::Black => Color32::from_rgb(24, 26, 32),
        NamedColor::Red => Color32::from_rgb(224, 108, 117),
        NamedColor::Green => Color32::from_rgb(152, 195, 121),
        NamedColor::Yellow => Color32::from_rgb(229, 192, 123),
        NamedColor::Blue => Color32::from_rgb(97, 175, 239),
        NamedColor::Magenta => Color32::from_rgb(198, 120, 221),
        NamedColor::Cyan => Color32::from_rgb(86, 182, 194),
        NamedColor::White => Color32::from_rgb(220, 223, 228),
        NamedColor::BrightBlack => Color32::from_rgb(92, 99, 112),
        NamedColor::BrightRed => Color32::from_rgb(239, 124, 132),
        NamedColor::BrightGreen => Color32::from_rgb(169, 209, 138),
        NamedColor::BrightYellow => Color32::from_rgb(238, 206, 142),
        NamedColor::BrightBlue => Color32::from_rgb(121, 190, 245),
        NamedColor::BrightMagenta => Color32::from_rgb(211, 141, 232),
        NamedColor::BrightCyan => Color32::from_rgb(107, 198, 209),
        NamedColor::BrightWhite => Color32::from_rgb(245, 247, 250),
        NamedColor::Foreground | NamedColor::BrightForeground => theme.term_fg,
        NamedColor::DimForeground => theme.term_fg.gamma_multiply(0.7),
        NamedColor::Background => theme.term_bg,
        NamedColor::Cursor => theme.term_cursor,
        NamedColor::DimBlack => Color32::from_rgb(18, 20, 25),
        NamedColor::DimRed => Color32::from_rgb(168, 81, 88),
        NamedColor::DimGreen => Color32::from_rgb(114, 146, 91),
        NamedColor::DimYellow => Color32::from_rgb(172, 144, 92),
        NamedColor::DimBlue => Color32::from_rgb(73, 131, 179),
        NamedColor::DimMagenta => Color32::from_rgb(148, 90, 166),
        NamedColor::DimCyan => Color32::from_rgb(64, 136, 145),
        NamedColor::DimWhite => Color32::from_rgb(165, 167, 171),
        #[allow(unreachable_patterns)]
        _ => {
            if is_fg {
                theme.term_fg
            } else {
                theme.term_bg
            }
        }
    }
}

fn xterm_256_color(idx: u8, theme: &AppTheme, is_fg: bool) -> Color32 {
    match idx {
        0 => named_terminal_color(NamedColor::Black, theme, is_fg),
        1 => named_terminal_color(NamedColor::Red, theme, is_fg),
        2 => named_terminal_color(NamedColor::Green, theme, is_fg),
        3 => named_terminal_color(NamedColor::Yellow, theme, is_fg),
        4 => named_terminal_color(NamedColor::Blue, theme, is_fg),
        5 => named_terminal_color(NamedColor::Magenta, theme, is_fg),
        6 => named_terminal_color(NamedColor::Cyan, theme, is_fg),
        7 => named_terminal_color(NamedColor::White, theme, is_fg),
        8 => named_terminal_color(NamedColor::BrightBlack, theme, is_fg),
        9 => named_terminal_color(NamedColor::BrightRed, theme, is_fg),
        10 => named_terminal_color(NamedColor::BrightGreen, theme, is_fg),
        11 => named_terminal_color(NamedColor::BrightYellow, theme, is_fg),
        12 => named_terminal_color(NamedColor::BrightBlue, theme, is_fg),
        13 => named_terminal_color(NamedColor::BrightMagenta, theme, is_fg),
        14 => named_terminal_color(NamedColor::BrightCyan, theme, is_fg),
        15 => named_terminal_color(NamedColor::BrightWhite, theme, is_fg),
        16..=231 => {
            let n = idx - 16;
            let r = n / 36;
            let g = (n % 36) / 6;
            let b = n % 6;
            let map = |c: u8| if c == 0 { 0 } else { 55 + c * 40 };
            Color32::from_rgb(map(r), map(g), map(b))
        }
        232..=255 => {
            let v = 8 + (idx - 232) * 10;
            Color32::from_rgb(v, v, v)
        }
    }
}
