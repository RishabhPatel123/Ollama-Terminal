use std::path::PathBuf;

use anyhow::{bail, Context};
use tracing::info;
use tracing_subscriber::EnvFilter;

use ollama_term_agent::config::{AppPaths, APP_DISPLAY_NAME};
use ollama_term_agent::ui::OllamaTermApp;

#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct CliArgs {
    smoke_headless: bool,
    software_gl: bool,
    data_dir: Option<PathBuf>,
}

fn parse_args<I, S>(args: I) -> anyhow::Result<CliArgs>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let mut parsed = CliArgs::default();
    let mut iter = args.into_iter().map(Into::into);
    // Skip argv[0]
    let _ = iter.next();

    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--smoke-headless" => parsed.smoke_headless = true,
            "--software-gl" => parsed.software_gl = true,
            "--data-dir" => {
                let val = iter
                    .next()
                    .context("--data-dir requires a path argument")?;
                if val.trim().is_empty() {
                    bail!("--data-dir path cannot be empty");
                }
                parsed.data_dir = Some(PathBuf::from(val));
            }
            s if s.starts_with("--data-dir=") => {
                let val = &s["--data-dir=".len()..];
                if val.trim().is_empty() {
                    bail!("--data-dir= path cannot be empty");
                }
                parsed.data_dir = Some(PathBuf::from(val));
            }
            other => {
                bail!("unrecognized CLI flag: {other}");
            }
        }
    }

    Ok(parsed)
}

fn init_tracing() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .try_init();
}

fn main() -> anyhow::Result<()> {
    init_tracing();

    let cli = parse_args(std::env::args())?;

    if cli.software_gl {
        if std::env::var_os("LIBGL_ALWAYS_SOFTWARE").is_none() {
            std::env::set_var("LIBGL_ALWAYS_SOFTWARE", "1");
        }
        if std::env::var_os("GALLIUM_DRIVER").is_none() {
            std::env::set_var("GALLIUM_DRIVER", "llvmpipe");
        }
        info!("--software-gl requested; enabled software OpenGL environment hints");
    }

    let paths = AppPaths::resolve(cli.data_dir.as_deref())?;
    paths
        .ensure_dirs()
        .with_context(|| format!("failed to initialize data dir {}", paths.data_dir.display()))?;

    info!(
        data_dir = %paths.data_dir.display(),
        portable = paths.portable_mode,
        smoke_headless = cli.smoke_headless,
        "starting {APP_DISPLAY_NAME}"
    );

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1360.0, 840.0])
            .with_min_inner_size([860.0, 540.0])
            .with_title(APP_DISPLAY_NAME),
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    };

    let smoke_headless = cli.smoke_headless;
    eframe::run_native(
        APP_DISPLAY_NAME,
        native_options,
        Box::new(move |cc| {
            let app = OllamaTermApp::new(cc, paths, smoke_headless)?;
            Ok(Box::new(app))
        }),
    )
    .map_err(|err| anyhow::anyhow!("eframe failed to run: {err}"))?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cli_flags() {
        let args = parse_args([
            "ollama-term-agent",
            "--smoke-headless",
            "--software-gl",
            "--data-dir",
            "/tmp/ota",
        ])
        .expect("parse args");
        assert!(args.smoke_headless);
        assert!(args.software_gl);
        assert_eq!(args.data_dir, Some(PathBuf::from("/tmp/ota")));
    }

    #[test]
    fn parses_equals_data_dir() {
        let args = parse_args(["ollama-term-agent", "--data-dir=./my-data"])
            .expect("parse --data-dir=");
        assert_eq!(args.data_dir, Some(PathBuf::from("./my-data")));
        assert!(!args.smoke_headless);
        assert!(!args.software_gl);
    }

    #[test]
    fn rejects_unknown_flag() {
        let err = parse_args(["ollama-term-agent", "--bogus"]).unwrap_err();
        assert!(err.to_string().contains("unrecognized CLI flag"));
    }
}
