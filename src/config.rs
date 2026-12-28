use std::path::{Path, PathBuf};

use anyhow::Context;
use directories::ProjectDirs;

/// Application identifiers and filenames.
pub const APP_NAME: &str = "ollama-term-agent";
pub const APP_DISPLAY_NAME: &str = "Ollama Terminal Agent";
pub const ORG_QUALIFIER: &str = "io";
pub const ORG_NAME: &str = "ollama-term-agent";
pub const DB_FILENAME: &str = "agent.db";
pub const ATTACHMENTS_DIR_NAME: &str = "attachments";
pub const PORTABLE_FLAG_FILENAME: &str = "portable.flag";
pub const PORTABLE_DATA_DIR_NAME: &str = "data";

/// Client-side Ollama request & context defaults.
pub const DEFAULT_NUM_CTX: u32 = 16_384;
pub const MIN_NUM_CTX: u32 = 1_024;
pub const MAX_NUM_CTX_CAP: u32 = 262_144;
pub const DEFAULT_BASE_URL: &str = "http://127.0.0.1:11434";

/// HTTP client timeouts (seconds).
pub const HTTP_CONNECT_TIMEOUT_SECS: u64 = 10;
pub const HTTP_REQUEST_TIMEOUT_SECS: u64 = 60;
pub const HTTP_CHAT_HEADERS_TIMEOUT_SECS: u64 = 240;
pub const HTTP_STREAM_IDLE_TIMEOUT_SECS: u64 = 120;

/// Vision image preprocessing limits.
pub const VISION_DEFAULT_MAX_DIM: u32 = 1_280;
pub const VISION_MAX_DIM_CAP: u32 = 2_048;
pub const VISION_MAX_BYTES: usize = 1_572_864; // 1.5 MiB

/// Structured command runner & safety engine defaults.
pub const DEFAULT_COMMAND_TIMEOUT_SECS: u64 = 30;
pub const MIN_COMMAND_TIMEOUT_SECS: u64 = 1;
pub const MAX_COMMAND_TIMEOUT_SECS: u64 = 300;
pub const MAX_STREAM_EXCERPT_BYTES: usize = 12 * 1024;
pub const MAX_STREAM_EXCERPT_LINES: usize = 250;
pub const MAX_TURBO_STEPS: usize = 10;
pub const MAX_AGENT_TURN_DEPTH: usize = 20;

/// Interactive PTY defaults.
pub const PTY_DEFAULT_ROWS: u16 = 24;
pub const PTY_DEFAULT_COLS: u16 = 80;
pub const PTY_RING_BUFFER_LINES: usize = 500;

/// Resolved filesystem paths for application state, SQLite database, and vision attachments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppPaths {
    pub data_dir: PathBuf,
    pub db_path: PathBuf,
    pub attachments_dir: PathBuf,
    pub portable_mode: bool,
}

impl AppPaths {
    /// Resolve application paths from an optional `--data-dir` CLI override,
    /// falling back to portable mode if `portable.flag` sits beside the executable,
    /// and otherwise using OS-standard `directories::ProjectDirs`.
    pub fn resolve(cli_data_dir: Option<&Path>) -> anyhow::Result<Self> {
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf));
        Self::resolve_with_exe_dir(cli_data_dir, exe_dir.as_deref())
    }

    /// Deterministic path resolution helper parameterized by executable directory for testing.
    pub fn resolve_with_exe_dir(
        cli_data_dir: Option<&Path>,
        exe_dir: Option<&Path>,
    ) -> anyhow::Result<Self> {
        if let Some(dir) = cli_data_dir {
            let data_dir = dir.to_path_buf();
            let portable_mode = data_dir.join(PORTABLE_FLAG_FILENAME).exists();
            return Ok(Self::from_data_dir(data_dir, portable_mode));
        }

        if let Some(exe) = exe_dir {
            if exe.join(PORTABLE_FLAG_FILENAME).is_file() {
                let data_dir = exe.join(PORTABLE_DATA_DIR_NAME);
                return Ok(Self::from_data_dir(data_dir, true));
            }
        }

        let proj_dirs = ProjectDirs::from(ORG_QUALIFIER, ORG_NAME, APP_NAME)
            .context("unable to determine OS application data directory via ProjectDirs")?;
        let data_dir = proj_dirs.data_local_dir().to_path_buf();
        Ok(Self::from_data_dir(data_dir, false))
    }

    fn from_data_dir(data_dir: PathBuf, portable_mode: bool) -> Self {
        let db_path = data_dir.join(DB_FILENAME);
        let attachments_dir = data_dir.join(ATTACHMENTS_DIR_NAME);
        Self {
            data_dir,
            db_path,
            attachments_dir,
            portable_mode,
        }
    }

    /// Ensure the root data directory and attachments directory exist on disk.
    pub fn ensure_dirs(&self) -> std::io::Result<()> {
        std::fs::create_dir_all(&self.data_dir)?;
        std::fs::create_dir_all(&self.attachments_dir)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_cli_data_dir_override() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let custom = tmp.path().join("custom_data");
        let paths =
            AppPaths::resolve_with_exe_dir(Some(&custom), None).expect("resolve cli data_dir");
        assert_eq!(paths.data_dir, custom);
        assert_eq!(paths.db_path, custom.join(DB_FILENAME));
        assert_eq!(paths.attachments_dir, custom.join(ATTACHMENTS_DIR_NAME));
        assert!(!paths.portable_mode);
        paths.ensure_dirs().expect("ensure_dirs");
        assert!(paths.data_dir.is_dir());
        assert!(paths.attachments_dir.is_dir());
    }

    #[test]
    fn resolves_portable_mode_when_flag_present() {
        let tmp = tempfile::tempdir().expect("tempdir");
        std::fs::write(tmp.path().join(PORTABLE_FLAG_FILENAME), b"").expect("write flag");
        let paths =
            AppPaths::resolve_with_exe_dir(None, Some(tmp.path())).expect("resolve portable");
        assert!(paths.portable_mode);
        assert_eq!(paths.data_dir, tmp.path().join(PORTABLE_DATA_DIR_NAME));
        assert_eq!(paths.db_path, paths.data_dir.join(DB_FILENAME));
        assert_eq!(
            paths.attachments_dir,
            paths.data_dir.join(ATTACHMENTS_DIR_NAME)
        );
    }

    #[test]
    fn cli_data_dir_overrides_portable_flag() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let exe_dir = tmp.path().join("bin");
        let override_dir = tmp.path().join("override");
        std::fs::create_dir_all(&exe_dir).expect("create exe_dir");
        std::fs::write(exe_dir.join(PORTABLE_FLAG_FILENAME), b"").expect("write flag");

        let paths = AppPaths::resolve_with_exe_dir(Some(&override_dir), Some(&exe_dir))
            .expect("resolve override");
        assert_eq!(paths.data_dir, override_dir);
        assert!(!paths.portable_mode);
    }

    #[test]
    fn resolves_project_dirs_when_no_override_or_flag() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let paths =
            AppPaths::resolve_with_exe_dir(None, Some(tmp.path())).expect("resolve default");
        assert!(!paths.portable_mode);
        assert!(paths.data_dir.ends_with(APP_NAME) || paths.data_dir.to_string_lossy().contains(APP_NAME));
        assert_eq!(paths.db_path, paths.data_dir.join(DB_FILENAME));
    }
}
