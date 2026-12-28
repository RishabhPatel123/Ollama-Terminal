# Ollama Terminal Agent (`ollama-term-agent`)

A standalone, pure-Rust native desktop GUI application for **Windows 10/11** and **Linux** (including **Kali Linux**, Ubuntu, Debian, Arch, Fedora) that connects to your remote **Ollama** server (such as a GPU-backed Google Colab + `trycloudflare.com` tunnel or LAN/VPS host) and pairs an AI chat workspace with local device awareness and dual-channel terminal execution.

Built with `eframe`/`egui` (`glow` OpenGL), `alacritty_terminal`, `portable-pty`, bundled `rusqlite` (SQLite 3 + FTS5), and `reqwest` (`rustls-tls`)—**zero WebView (`webkit2gtk`/`WebView2`), zero OpenSSL, zero Python, zero Node.js, and zero Docker runtime dependencies**.

---

## What It Can Do

* **Use One Remote Ollama Brain Across All Your Devices:** Install the single binary on each Windows or Linux machine without running local LLM weights. Switch rotating `trycloudflare.com` URLs in one click (**Paste URL** + **Reconnect**), save multiple endpoint/model profiles, and pass optional Bearer tokens or custom HTTP headers.
* **Full Client-Side Ollama Controls (No Server Edits Required):** Inspect `/api/tags`, `/api/show` (`vision`, `tools`, `thinking`, `serving_context_length`), and `/api/ps` (active model VRAM vs CPU status). Tune `num_ctx` (presets `8192`, `16384`, `32768`), `num_predict`, `temperature`, `top_p`, `top_k`, `repeat_penalty`, `seed`, `stop`, `keep_alive`, and `think` directly in the GUI.
* **Live Device Awareness:** Automatically detects host OS/distro, architecture, hostname, active shell (`powershell`/`pwsh`/`bash`/`sh`), current working directory (`CWD`), elevation status (`Administrator` / `root`), and optional workspace snippets (directory listing / git status)—with zero raw environment-variable dumps and deterministic secret redaction.
* **Rich Markdown Chat + Thinking + Vision:**
  * Pure-Rust GFM Markdown rendering for headings, tables, lists, blockquotes, links, and fenced code blocks with 1-click **Copy** and **Run in Terminal** buttons.
  * **Thinking support:** Quick composer **Think** selector (`Model Default`, `true`, `false`, `low`, `medium`, `high`), collapsible live and saved **Thinking Trace**, plus fallback `<think>...</think>` tag extraction for models that emit tags inline.
  * **Vision uploads:** Drag-and-drop, file picker (**Attach Image**), or manual **Image Path...** for PNG/JPEG/WebP images (automatically resized/compressed and base64-encoded when `/api/show` reports `vision` support).
* **Dual-Channel Terminal + Background Jobs:**
  * **Structured AI Runner (`run_command`):** Non-interactive foreground execution (`1–300s`, default `30s`) with ANSI stripping, separate `stdout`/`stderr`, exact exit codes, and `12 KiB / 250 lines` bounded output.
  * **Managed Background Jobs (`background=true` + `manage_job`):** Detached process trees for long/unbounded tasks (builds, long scans, password recovery) with a live **Jobs** drawer to inspect output tails, stop jobs, or send output to chat.
  * **Interactive Human PTY Pane:** Real `ConPTY` (Windows) / `openpty` (Linux) terminal beside chat for `sudo` password prompts, SSH, and interactive CLIs, with **Tail 30**, **Tail 80**, **Send Selection**, `A-`/`A+` font zoom, and 1-click **Run in Interactive Terminal**.
* **6 Flat Tools Tuned for 9B+ Models:** `run_command`, `manage_job`, `read_file`, `write_file`, `list_dir`, and `search_knowledge`—covering file editing, app discovery (`winget`, `dpkg`, `rpm`, `pacman`, `flatpak`), non-interactive package install/uninstall, and bounded `--help`/`man`/`Get-Help` lookups.
* **Client-Side Safety Engine (`Review` / `Auto` / `Turbo`):**
  * **Review:** Prompts approval (with editable command & diff preview) for every tool call.
  * **Auto:** Auto-runs read-only probes, `manage_job` reads, and safe workspace writes; escalates package installs, privilege wrappers (`sudo`, `doas`, `su`, `runas`, `pkexec`, `gsudo`), sensitive/outside-workspace writes, and obfuscated/remote-piped scripts.
  * **Turbo:** Auto-runs up to 10 consecutive steps with a **Continue Turbo (+10)** circuit breaker and 3-repeat / `A-B-A-B` `LoopDetector`, while enforcing a non-bypassable catastrophic-pattern blocklist (`rm -rf /`, disk formatting, credential/boot destruction) and escalating remote-piped/obfuscated commands.
* **AI Memory Compaction + Scoped Knowledge Storage:**
  * **AI Memory Compaction:** Keeps full raw chat history in SQLite while summarizing older turns into persistent memory—offering a **Compact** button at **≥ 50%** context usage and auto-compacting at **≥ 90%** without splitting tool-call pairs.
  * **Knowledge & Rules (`Rules` drawer):** Store Markdown/text rules scoped to `Global`, `Profile`, or `OS:Windows` / `OS:Linux` as **Always-On** (token-metered in sidebar) or **On-Demand** (`@slug` picker or FTS5 `search_knowledge`).
  * **Immutable Command Audit Logs (`Logs` drawer):** Records channel, mode, decision, scrubbed command, exit code, duration, and output excerpts in SQLite.

---

## Startup Guide — Windows 10 / 11

### Option A: Public Download from GitHub Releases (No Login Required)
Download directly from **[GitHub Releases](https://github.com/RishabhPatel123/Ollama-Terminal/releases/latest)**:
* **Windows Installer (`.exe`):** [`ollama-term-agent-windows-x86_64-setup.exe`](https://github.com/RishabhPatel123/Ollama-Terminal/releases/latest/download/ollama-term-agent-windows-x86_64-setup.exe) (adds Start Menu shortcut and uninstaller)
* **Portable ZIP (no install):** [`ollama-term-agent-windows-x86_64.zip`](https://github.com/RishabhPatel123/Ollama-Terminal/releases/latest/download/ollama-term-agent-windows-x86_64.zip)

Run from PowerShell or double-click `ollama-term-agent.exe`:
```powershell
.\ollama-term-agent.exe
```
* **Administrator tasks:** Windows does not allow elevating an existing non-admin terminal tab in-place. If you want AI commands or the ConPTY pane to hold an Administrator token, right-click `ollama-term-agent.exe` → **Run as administrator**.
* **Portable mode:** Create an empty `portable.flag` file beside `ollama-term-agent.exe` to store `agent.db` and `attachments\` in `.\data\` next to the `.exe`.

### Option B: Build from Source on Windows
**Prerequisites:**
* [Rust toolchain](https://rustup.rs/) (`rustc >= 1.80`, `x86_64-pc-windows-msvc`)
* Visual Studio Build Tools with **Desktop development with C++** (MSVC + Windows SDK, needed to compile bundled SQLite and `ring`)

```powershell
# Run from "x64 Native Tools Command Prompt for VS" or initialize vcvars64.bat first:
cmd /c 'call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" && cargo test --locked && cargo build --release --locked'
```
The standalone executable is output at `target\release\ollama-term-agent.exe`.

---

## Startup Guide — Linux & Kali Linux

### Option A: Public Package / Binary from GitHub Releases (Recommended, No Login Required)

#### 1. Debian / Kali / Ubuntu (`.deb` package — auto-installs OpenGL & X11 runtime deps + launcher icon)
```bash
curl -fLO https://github.com/RishabhPatel123/Ollama-Terminal/releases/latest/download/ollama-term-agent-linux-amd64.deb
sudo apt update
sudo apt install -y ./ollama-term-agent-linux-amd64.deb
ollama-term-agent
```

#### 2. Portable Tarball (any Linux distro, no `sudo` needed)
```bash
curl -fLO https://github.com/RishabhPatel123/Ollama-Terminal/releases/latest/download/ollama-term-agent-linux-x86_64.tar.gz
tar -xzf ollama-term-agent-linux-x86_64.tar.gz
chmod +x ollama-term-agent
./ollama-term-agent
```
* **VM / Headless / OpenGL fallback:** If running inside VirtualBox, VMware, QEMU, or Xvfb without hardware 3D acceleration, pass `--software-gl`:
  ```bash
  ollama-term-agent --software-gl
  ```
* **`sudo` commands:** Because `run_command` executes non-interactively without a TTY, click **Run in Interactive Terminal** on the approval card when a command requires a `sudo` password, enter your password in the right-side PTY terminal, then click **Tail 30** / **Tail 80** to send the output back to chat.

### Option B: Build from Source on Kali Linux / Debian / Ubuntu
1. Install the C toolchain and X11/Wayland/OpenGL development headers (no WebKitGTK or GTK WebView packages needed):
   ```bash
   sudo apt update
   sudo apt install -y build-essential pkg-config \
     libgl1-mesa-dev libegl1-mesa-dev libxkbcommon-dev libxkbcommon-x11-0 \
     libwayland-dev libx11-dev libxcb1-dev libxcursor-dev \
     libxi-dev libxrandr-dev libgl1-mesa-dri
   ```
2. Install Rust (if not installed) and build:
   ```bash
   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
   source "$HOME/.cargo/env"
   cargo test --locked
   cargo build --release --locked
   ```
3. Launch `./target/release/ollama-term-agent` (or `./target/release/ollama-term-agent --software-gl`).

---

## Connecting Your Remote Ollama Server (e.g. Google Colab)

1. **Expose Ollama on the remote host:**
   * Ensure your Colab runtime is using a **GPU** (CPU-only instances show `CPU (0 VRAM)` in the app and are much slower).
   * Start Ollama listening externally (or tunnel port `11434` via `cloudflared` / Tailscale / SSH):
     ```bash
     export OLLAMA_HOST=0.0.0.0:11434
     ollama serve
     ```
     Pull a tool-capable model (for example `qwen2.5:7b` / `qwen3.5:9b` / `llama3.1:8b`).
2. **Connect in the app:**
   * Paste your endpoint URL (e.g. `https://<id>.trycloudflare.com` or `http://192.168.1.50:11434`) into the **URL** box (or click **Paste URL**), then click **Reconnect**.
   * Verify the status badge turns **Online** and select your model from the **Model** dropdown.
   * Open **Settings** if you want to adjust `num_ctx`, `temperature`, `keep_alive`, Bearer token, or custom headers, then click **Save Profile**.

---

## CLI Flags & Shortcuts

| Flag | Description |
|---|---|
| `--software-gl` | Forces `LIBGL_ALWAYS_SOFTWARE=1` & `GALLIUM_DRIVER=llvmpipe` (Mesa software rendering) |
| `--data-dir <PATH>` | Stores `agent.db` and `attachments/` in `<PATH>` instead of default OS data dir |
| `--smoke-headless` | Renders 3 frames and exits cleanly (`0`) for CI/headless verification |

**Shortcuts:**
* **Chat Composer:** `Enter` sends when **Enter sends** is checked (`Shift+Enter` for newline); `Ctrl+Enter` always sends; `Esc` cancels an active turn or compaction.
* **Interactive Terminal:** `Ctrl+Shift+C` copies selection; `Ctrl+Shift+V` (or right-click) pastes clipboard into the PTY.

---

## Architecture & Tech Stack

* **GUI & Rendering:** `eframe` / `egui` (`glow` backend, `wgpu` disabled) + OS symbol font fallbacks
* **Terminal & Execution:** `alacritty_terminal`, `portable-pty`, isolated Win32 Job Objects / Unix `setsid` + `killpg` (`src/exec/`)
* **Storage & Search:** Bundled `rusqlite` SQLite 3 + FTS5 with `PRAGMA user_version = 2` migrations and `command_logs` immutability triggers (`src/storage/`)
* **Networking & Privacy:** `reqwest` (`rustls-tls`), `tokio`, `image` resizing, and deterministic secret redaction before network egress, disk persistence, and UI errors (`src/redaction.rs`, `src/ollama/`)
* **Agent & Safety:** `AgentRunner`, `GoalProgress`, AI memory compaction, `SafetyEngine`, and 6 flat tools (`src/agent/`, `src/safety/`, `src/tools/`)
