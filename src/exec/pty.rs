use std::collections::VecDeque;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};

use alacritty_terminal::event::{Event, EventListener};
use alacritty_terminal::grid::Dimensions;
use alacritty_terminal::index::{Column, Line};
use alacritty_terminal::sync::FairMutex;
use alacritty_terminal::term::cell::{Flags, LineLength};
use alacritty_terminal::term::Config as TermConfig;
use alacritty_terminal::vte::ansi::{Processor, Rgb};
use alacritty_terminal::Term;
use anyhow::Context;
use portable_pty::{native_pty_system, ChildKiller, CommandBuilder, MasterPty, PtySize};

use crate::redaction;

/// Default maximum lines retained in the bounded PTY tail ring buffer.
pub const DEFAULT_PTY_TAIL_CAPACITY: usize = 500;

/// Repaint callback invoked whenever PTY output arrives or status changes.
pub type RepaintCallback = Arc<dyn Fn() + Send + Sync>;

/// Lifecycle status of an [`InteractivePty`] session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PtyStatus {
    Running,
    Exited(Option<u32>),
}

/// Configuration for spawning an [`InteractivePty`] session.
#[derive(Debug, Clone)]
pub struct PtyConfig {
    pub rows: u16,
    pub cols: u16,
    pub cwd: PathBuf,
    pub shell: Option<String>,
    pub tail_capacity: usize,
    pub dynamic_secrets: Vec<String>,
}

impl Default for PtyConfig {
    fn default() -> Self {
        Self {
            rows: 24,
            cols: 80,
            cwd: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            shell: None,
            tail_capacity: DEFAULT_PTY_TAIL_CAPACITY,
            dynamic_secrets: Vec::new(),
        }
    }
}

/// Grid dimensions adapter for [`alacritty_terminal::Term`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PtyDimensions {
    pub rows: usize,
    pub cols: usize,
}

impl PtyDimensions {
    pub fn new(rows: u16, cols: u16) -> Self {
        Self {
            rows: (rows as usize).max(1),
            cols: (cols as usize).max(2),
        }
    }
}

impl Dimensions for PtyDimensions {
    fn total_lines(&self) -> usize {
        self.rows
    }

    fn screen_lines(&self) -> usize {
        self.rows
    }

    fn columns(&self) -> usize {
        self.cols
    }
}

/// Event listener running inside the PTY reader thread.
///
/// Forwards `Event::PtyWrite` (including `ESC[6n` DSR) and `Event::ColorRequest`
/// directly to the dedicated PTY writer channel without waiting for a GUI render frame.
#[derive(Clone)]
pub struct PtyEventListener {
    writer_tx: Arc<Mutex<Option<mpsc::Sender<Vec<u8>>>>>,
    repaint_cb: Option<RepaintCallback>,
    status: Arc<Mutex<PtyStatus>>,
}

impl PtyEventListener {
    pub fn new(
        writer_tx: mpsc::Sender<Vec<u8>>,
        repaint_cb: Option<RepaintCallback>,
        status: Arc<Mutex<PtyStatus>>,
    ) -> Self {
        Self::with_shared_writer(Arc::new(Mutex::new(Some(writer_tx))), repaint_cb, status)
    }

    pub(crate) fn with_shared_writer(
        writer_tx: Arc<Mutex<Option<mpsc::Sender<Vec<u8>>>>>,
        repaint_cb: Option<RepaintCallback>,
        status: Arc<Mutex<PtyStatus>>,
    ) -> Self {
        Self {
            writer_tx,
            repaint_cb,
            status,
        }
    }

    fn send_to_writer(&self, bytes: Vec<u8>) {
        if let Ok(guard) = self.writer_tx.lock() {
            if let Some(tx) = guard.as_ref() {
                let _ = tx.send(bytes);
            }
        }
    }

    fn request_repaint(&self) {
        if let Some(cb) = &self.repaint_cb {
            cb();
        }
    }
}

impl EventListener for PtyEventListener {
    fn send_event(&self, event: Event) {
        match event {
            Event::PtyWrite(text) => {
                // Immediately enqueue response (e.g., ESC[6n DSR `\x1b[row;colR`, DA `\x1b[?6c`)
                // directly on the reader thread so zero GUI-frame deadlock can occur.
                self.send_to_writer(text.into_bytes());
            }
            Event::ColorRequest(index, formatter) => {
                let rgb = default_palette_rgb(index);
                let response = formatter(rgb);
                self.send_to_writer(response.into_bytes());
            }
            Event::Exit => {
                if let Ok(mut st) = self.status.lock() {
                    if *st == PtyStatus::Running {
                        *st = PtyStatus::Exited(None);
                    }
                }
                self.request_repaint();
            }
            Event::ChildExit(code) => {
                if let Ok(mut st) = self.status.lock() {
                    *st = PtyStatus::Exited(u32::try_from(code).ok());
                }
                self.request_repaint();
            }
            Event::Wakeup
            | Event::Title(_)
            | Event::ResetTitle
            | Event::Bell
            | Event::CursorBlinkingChange => {
                self.request_repaint();
            }
            Event::MouseCursorDirty
            | Event::ClipboardStore(_, _)
            | Event::ClipboardLoad(_, _)
            | Event::TextAreaSizeRequest(_) => {}
        }
    }
}

fn default_palette_rgb(index: usize) -> Rgb {
    match index {
        0 => Rgb { r: 24, g: 26, b: 32 },     // Black
        1 => Rgb { r: 224, g: 108, b: 117 },  // Red
        2 => Rgb { r: 152, g: 195, b: 121 },  // Green
        3 => Rgb { r: 229, g: 192, b: 123 },  // Yellow
        4 => Rgb { r: 97, g: 175, b: 239 },   // Blue
        5 => Rgb { r: 198, g: 120, b: 221 },  // Magenta
        6 => Rgb { r: 86, g: 182, b: 194 },   // Cyan
        7 => Rgb { r: 220, g: 223, b: 228 },  // White
        8 => Rgb { r: 92, g: 99, b: 112 },    // Bright Black
        9 => Rgb { r: 239, g: 124, b: 132 },  // Bright Red
        10 => Rgb { r: 169, g: 209, b: 138 }, // Bright Green
        11 => Rgb { r: 238, g: 206, b: 142 }, // Bright Yellow
        12 => Rgb { r: 121, g: 190, b: 245 }, // Bright Blue
        13 => Rgb { r: 211, g: 141, b: 232 }, // Bright Magenta
        14 => Rgb { r: 107, g: 198, b: 209 }, // Bright Cyan
        15 => Rgb { r: 245, g: 247, b: 250 }, // Bright White
        256 | 267 => Rgb { r: 224, g: 228, b: 234 }, // Foreground / Bright Foreground
        257 | 268 => Rgb { r: 20, g: 22, b: 27 },    // Background / Dim Background
        258 => Rgb { r: 224, g: 228, b: 234 },       // Cursor
        _ => Rgb { r: 224, g: 228, b: 234 },
    }
}

/// Interactive human PTY backend (Channel B) using `portable-pty` (`ConPTY` / `openpty`)
/// and `alacritty_terminal::Term`.
pub struct InteractivePty {
    term: Arc<FairMutex<Term<PtyEventListener>>>,
    writer_tx: Arc<Mutex<Option<mpsc::Sender<Vec<u8>>>>>,
    master: Option<Box<dyn MasterPty + Send>>,
    child_killer: Option<Box<dyn ChildKiller + Send + Sync>>,
    status: Arc<Mutex<PtyStatus>>,
    tail_ring: Arc<Mutex<VecDeque<String>>>,
    tail_capacity: usize,
    dynamic_secrets: Vec<String>,
    repaint_cb: Option<RepaintCallback>,
    reader_handle: Option<JoinHandle<()>>,
    writer_handle: Option<JoinHandle<()>>,
    reaper_handle: Option<JoinHandle<()>>,
}

impl InteractivePty {
    /// Spawn a new interactive PTY shell session.
    pub fn spawn(config: PtyConfig, repaint_cb: Option<RepaintCallback>) -> anyhow::Result<Self> {
        let rows = config.rows.max(1);
        let cols = config.cols.max(2);
        let tail_capacity = config.tail_capacity.max(1);

        let pty_system = native_pty_system();
        let pair = pty_system
            .openpty(PtySize {
                rows,
                cols,
                pixel_width: 0,
                pixel_height: 0,
            })
            .context("failed to open native PTY")?;

        let cmd = build_interactive_shell_cmd(&config);
        let mut child = pair
            .slave
            .spawn_command(cmd)
            .context("failed to spawn interactive shell inside PTY")?;
        // Drop slave immediately in parent so EOF/EIO propagates cleanly on child exit.
        drop(pair.slave);

        let child_killer = child.clone_killer();
        let mut reader = pair
            .master
            .try_clone_reader()
            .context("failed to clone PTY master reader")?;
        let mut writer = pair
            .master
            .take_writer()
            .context("failed to take PTY master writer")?;

        let (writer_tx, writer_rx) = mpsc::channel::<Vec<u8>>();
        let shared_writer_tx = Arc::new(Mutex::new(Some(writer_tx)));
        let status = Arc::new(Mutex::new(PtyStatus::Running));
        let tail_ring = Arc::new(Mutex::new(VecDeque::with_capacity(tail_capacity)));

        let listener = PtyEventListener::with_shared_writer(
            shared_writer_tx.clone(),
            repaint_cb.clone(),
            status.clone(),
        );
        let term = Arc::new(FairMutex::new(Term::new(
            TermConfig::default(),
            &PtyDimensions::new(rows, cols),
            listener,
        )));

        // Dedicated PTY writer thread.
        let writer_handle = thread::Builder::new()
            .name("pty-writer".to_string())
            .spawn(move || {
                while let Ok(bytes) = writer_rx.recv() {
                    if bytes.is_empty() {
                        continue;
                    }
                    if writer.write_all(&bytes).is_err() {
                        break;
                    }
                    let _ = writer.flush();
                }
            })
            .context("failed to spawn PTY writer thread")?;

        // Dedicated PTY reader thread owning `alacritty_terminal::vte::ansi::Processor`.
        let reader_term = term.clone();
        let reader_tail = tail_ring.clone();
        let reader_repaint = repaint_cb.clone();
        let reader_handle = thread::Builder::new()
            .name("pty-reader".to_string())
            .spawn(move || {
                let mut processor: Processor = Processor::new();
                let mut buf = [0u8; 8192];
                loop {
                    match reader.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => {
                            let snapshot = {
                                let mut term_guard = reader_term.lock();
                                processor.advance(&mut *term_guard, &buf[..n]);
                                extract_grid_logical_lines(&term_guard, tail_capacity)
                            };
                            if let Ok(mut ring) = reader_tail.lock() {
                                ring.clear();
                                for line in snapshot {
                                    if ring.len() >= tail_capacity {
                                        ring.pop_front();
                                    }
                                    ring.push_back(line);
                                }
                            }
                            if let Some(cb) = &reader_repaint {
                                cb();
                            }
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(_) => break,
                    }
                }
            })
            .context("failed to spawn PTY reader thread")?;

        // Dedicated child reaper thread updating `PtyStatus`.
        let reaper_status = status.clone();
        let reaper_repaint = repaint_cb.clone();
        let reaper_handle = thread::Builder::new()
            .name("pty-reaper".to_string())
            .spawn(move || {
                let code = match child.wait() {
                    Ok(exit_status) => Some(exit_status.exit_code()),
                    Err(_) => None,
                };
                if let Ok(mut st) = reaper_status.lock() {
                    *st = PtyStatus::Exited(code);
                }
                if let Some(cb) = &reaper_repaint {
                    cb();
                }
            })
            .context("failed to spawn PTY reaper thread")?;

        Ok(Self {
            term,
            writer_tx: shared_writer_tx,
            master: Some(pair.master),
            child_killer: Some(child_killer),
            status,
            tail_ring,
            tail_capacity,
            dynamic_secrets: config.dynamic_secrets,
            repaint_cb,
            reader_handle: Some(reader_handle),
            writer_handle: Some(writer_handle),
            reaper_handle: Some(reaper_handle),
        })
    }

    /// Access the shared terminal grid protected by `FairMutex`.
    pub fn term(&self) -> &Arc<FairMutex<Term<PtyEventListener>>> {
        &self.term
    }

    /// Current status of the PTY shell (`Running` or `Exited(Option<u32>)`).
    pub fn status(&self) -> PtyStatus {
        self.status
            .lock()
            .map(|s| *s)
            .unwrap_or(PtyStatus::Exited(None))
    }

    /// Write raw bytes (keystrokes, escape sequences, pasted text) to the PTY input channel.
    pub fn write_input(&self, bytes: &[u8]) -> anyhow::Result<()> {
        if self.status() != PtyStatus::Running {
            anyhow::bail!("cannot write to exited PTY session");
        }
        let guard = self
            .writer_tx
            .lock()
            .map_err(|_| anyhow::anyhow!("PTY writer mutex poisoned"))?;
        let tx = guard
            .as_ref()
            .context("PTY writer channel is closed")?;
        tx.send(bytes.to_vec())
            .map_err(|_| anyhow::anyhow!("PTY writer thread has terminated"))?;
        Ok(())
    }

    /// Execute a command line inside the interactive PTY, submitting with `\r` (never `\n`).
    pub fn send_command_line(&self, cmd: &str) -> anyhow::Result<()> {
        let trimmed = cmd.trim_end_matches(['\r', '\n']);
        let mut payload = Vec::with_capacity(trimmed.len() + 1);
        payload.extend_from_slice(trimmed.as_bytes());
        payload.push(b'\r');
        self.write_input(&payload)
    }

    /// Resize both the underlying OS PTY and the `alacritty_terminal::Term` grid.
    pub fn resize(&self, rows: u16, cols: u16) -> anyhow::Result<()> {
        let rows = rows.max(1);
        let cols = cols.max(2);
        if let Some(master) = &self.master {
            master
                .resize(PtySize {
                    rows,
                    cols,
                    pixel_width: 0,
                    pixel_height: 0,
                })
                .context("failed to resize PTY master")?;
        }
        let mut term_guard = self.term.lock();
        term_guard.resize(PtyDimensions::new(rows, cols));
        Ok(())
    }

    /// Return up to the last `n` logical non-empty lines from the terminal,
    /// scrubbed with the configured profile secrets.
    pub fn tail_lines(&self, n: usize) -> String {
        let refs: Vec<&str> = self.dynamic_secrets.iter().map(String::as_str).collect();
        self.tail_lines_with_secrets(n, &refs)
    }

    /// Return up to the last `n` logical non-empty lines from the terminal,
    /// scrubbed with explicit `dynamic_secrets` plus static secret patterns.
    pub fn tail_lines_with_secrets(&self, n: usize, dynamic_secrets: &[&str]) -> String {
        if n == 0 {
            return String::new();
        }

        let lines = {
            let term_guard = self.term.lock();
            extract_grid_logical_lines(&term_guard, self.tail_capacity)
        };

        let source_lines = if !lines.is_empty() {
            lines
        } else {
            self.tail_ring
                .lock()
                .map(|r| r.iter().cloned().collect())
                .unwrap_or_default()
        };

        let start = source_lines.len().saturating_sub(n);
        let joined = source_lines[start..].join("\n");
        redaction::scrub_with_secrets(&joined, dynamic_secrets)
    }

    /// Update dynamic secrets used by [`Self::tail_lines`].
    pub fn set_dynamic_secrets(&mut self, secrets: Vec<String>) {
        self.dynamic_secrets = secrets;
    }

    /// Cleanly terminate the current PTY session and spawn a fresh one.
    pub fn restart(
        &mut self,
        config: PtyConfig,
        repaint_cb: Option<RepaintCallback>,
    ) -> anyhow::Result<()> {
        self.shutdown();
        let next_cb = repaint_cb.or_else(|| self.repaint_cb.clone());
        let fresh = Self::spawn(config, next_cb)?;
        *self = fresh;
        Ok(())
    }

    fn shutdown(&mut self) {
        // 1. Terminate child process first.
        if let Some(mut killer) = self.child_killer.take() {
            let _ = killer.kill();
        }

        // 2. Close shared writer channel (shared with PtyEventListener) so the writer thread
        // observes channel disconnect immediately, exits, and closes PTY stdin pipe.
        if let Ok(mut guard) = self.writer_tx.lock() {
            guard.take();
        }
        if let Some(handle) = self.writer_handle.take() {
            let _ = handle.join();
        }

        // 3. Drop master handle BEFORE joining reader thread: on Windows ConPTY,
        // `ClosePseudoConsole` signals EOF on the reader pipe and drains cleanly
        // while the reader thread is still running.
        drop(self.master.take());

        // 4. Join reaper & reader threads.
        if let Some(handle) = self.reaper_handle.take() {
            let _ = handle.join();
        }
        if let Some(handle) = self.reader_handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for InteractivePty {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn build_interactive_shell_cmd(config: &PtyConfig) -> CommandBuilder {
    let shell_program = resolve_interactive_shell(config.shell.as_deref());
    let mut cmd = CommandBuilder::new(&shell_program);

    #[cfg(windows)]
    {
        let lower = shell_program.to_ascii_lowercase();
        if lower.ends_with("powershell.exe")
            || lower.ends_with("powershell")
            || lower.ends_with("pwsh.exe")
            || lower.ends_with("pwsh")
        {
            cmd.arg("-NoLogo");
        }
    }

    if !config.cwd.as_os_str().is_empty() && config.cwd.is_dir() {
        cmd.cwd(&config.cwd);
    }

    cmd.env("TERM", "xterm-256color");
    cmd.env("COLORTERM", "truecolor");
    cmd
}

fn resolve_interactive_shell(preferred: Option<&str>) -> String {
    if let Some(explicit) = preferred.map(str::trim).filter(|s| !s.is_empty()) {
        return explicit.to_string();
    }

    #[cfg(windows)]
    {
        if has_executable_on_path("pwsh.exe") {
            "pwsh.exe".to_string()
        } else {
            "powershell.exe".to_string()
        }
    }

    #[cfg(unix)]
    {
        use std::path::Path;
        if let Some(shell_var) = std::env::var_os("SHELL") {
            let s = shell_var.to_string_lossy().trim().to_string();
            if !s.is_empty() && Path::new(&s).exists() {
                return s;
            }
        }
        if Path::new("/bin/bash").exists() {
            "/bin/bash".to_string()
        } else {
            "/bin/sh".to_string()
        }
    }

    #[cfg(not(any(windows, unix)))]
    {
        "sh".to_string()
    }
}

#[cfg(windows)]
fn has_executable_on_path(exe_name: &str) -> bool {
    if let Some(path_os) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_os) {
            if dir.join(exe_name).is_file() {
                return true;
            }
        }
    }
    false
}

/// Extract non-empty logical lines from `Term`'s scrollback + visible grid,
/// joining soft-wrapped rows and bounding to the last `max_lines`.
fn extract_grid_logical_lines<T>(term: &Term<T>, max_lines: usize) -> Vec<String> {
    let grid = term.grid();
    let topmost = grid.topmost_line().0;
    let bottommost = grid.bottommost_line().0;
    let cols = grid.columns();
    if cols == 0 {
        return Vec::new();
    }

    let mut logical_lines: Vec<String> = Vec::new();
    let mut current = String::new();

    for line_idx in topmost..=bottommost {
        let row = &grid[Line(line_idx)];
        let row_len = row.line_length().0.min(cols);

        for col_idx in 0..row_len {
            let cell = &row[Column(col_idx)];
            if !cell
                .flags
                .intersects(Flags::WIDE_CHAR_SPACER | Flags::LEADING_WIDE_CHAR_SPACER)
            {
                current.push(cell.c);
                for zw in cell.zerowidth().into_iter().flatten() {
                    current.push(*zw);
                }
            }
        }

        let is_wrapped = row_len == cols
            && row_len > 0
            && row[Column(row_len - 1)].flags.contains(Flags::WRAPLINE);

        if !is_wrapped {
            let trimmed = current.trim_end_matches(' ').to_string();
            if !trimmed.is_empty() {
                logical_lines.push(trimmed);
            }
            current.clear();
        }
    }

    if !current.is_empty() {
        let trimmed = current.trim_end_matches(' ').to_string();
        if !trimmed.is_empty() {
            logical_lines.push(trimmed);
        }
    }

    if logical_lines.len() > max_lines {
        let excess = logical_lines.len() - max_lines;
        logical_lines.drain(0..excess);
    }

    logical_lines
}
