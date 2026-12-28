# Implementation Plan — `ollama-term-agent`

**Target Platforms:** Windows 10/11 (`x86_64-pc-windows-msvc`, `+crt-static`) & Linux (`x86_64-unknown-linux-gnu`, `ubuntu-22.04` / `glibc 2.35` baseline)  
**Deliverable:** Single standalone pure-Rust native binary per OS — zero WebView (`webkit2gtk`, `wry`, `tao`, `webview2`), zero `openssl-sys`, zero system SQLite dependency, zero Python/Node/Docker runtime dependencies.

---

## 1. Architecture & Stack Choice

### 1.1 Native GUI Stack: `eframe` / `egui` (`glow` OpenGL backend, `wgpu` disabled)
- **Why `eframe` + `glow` over `iced` (`wgpu` / `tiny-skia`):**
  - **Linux Software Rasterizer Fallback:** `glow` (via `glutin`) runs natively on Mesa `llvmpipe` (`LIBGL_ALWAYS_SOFTWARE=1` or `--software-gl`) without requiring a Vulkan ICD (`lavapipe`) or bundling `naga`.
  - **Custom Terminal Grid Canvas:** Immediate-mode `egui::Painter` renders `alacritty_terminal`'s monospace cell grid, cursor styles, selection highlights, and scrollback with minimal retained-state synchronization overhead.
  - **Multi-Pane & Modal Ergonomics:** Built-in `SidePanel`, `CentralPanel`, `TopBottomPanel`, drawers, drag-and-drop (`raw.dropped_files`), and inline approval cards cleanly unify chat, PTY, and inspection drawers.
  - **Linux Headless Fallbacks:** `rfd` (`xdg-portal` + `tokio`, zero `libgtk-3.so`) and `arboard` (`wayland-data-control`) degrade non-fatally to status toasts + drag-and-drop/manual path input if a portal or clipboard daemon is absent.

### 1.2 Core Crate Stack
- **GUI:** `eframe` (`default-features = false`, `glow`, `default_fonts`, `wayland`, `x11`), `egui`, `egui_extras` (`image`)
- **Terminal & PTY:** `alacritty_terminal` + `portable-pty` (`ConPTY` on Windows, `openpty` on Linux)
- **Persistence:** `rusqlite` (`bundled`, `modern_sqlite`) compiling SQLite 3 + FTS5 statically
- **HTTP & Async:** `reqwest` (`default-features = false`, `json`, `stream`, `rustls-tls`), `tokio`, `tokio-util`, `futures-util`
- **OS Primitives:** `windows-sys` (Job Objects, `CreateProcessW`, `TokenElevation`) on Windows; `libc` (`setsid`, `killpg`, `geteuid`) on Unix
- **Utilities:** `serde`, `serde_json`, `sha2`, `hex`, `base64`, `image` (`png`, `jpeg`, `webp`), `regex`, `once_cell`, `chrono`, `uuid`, `directories`, `thiserror`, `anyhow`, `tracing`, `tracing-subscriber`, `hostname`

---

## 2. Module Layout

```text
src/
├── main.rs            # CLI flags (--smoke-headless, --software-gl, --data-dir), tracing, eframe entrypoint
├── lib.rs             # Public module exports for unit/integration tests
├── config.rs          # AppPaths (ProjectDirs, portable.flag, --data-dir) and runtime constants
├── redaction.rs       # Deterministic static + dynamic secret scrubber (egress, disk, UI errors)
├── storage/           # SQLite handle (Arc<Mutex<Connection>> + spawn_blocking), PRAGMA user_version migrations,
│   ├── mod.rs         # content-addressed SHA-256 attachment store + GC
│   ├── migrations.rs
│   ├── models.rs
│   ├── profiles.rs
│   ├── threads.rs
│   ├── command_logs.rs
│   └── knowledge.rs   # Scoped knowledge CRUD, token estimator, sanitized FTS5 search
├── ollama/            # Remote Ollama client (rotating trycloudflare.com URLs, custom headers/Bearer),
│   ├── mod.rs         # /api/tags, /api/show (serving_context_length & resolve_think), /api/ps, /api/chat NDJSON,
│   ├── types.rs       # vision resize/compression + raw base64, live context-budget calculator
│   ├── vision.rs
│   └── budget.rs
├── device/            # Inspectable DeviceContext (zero raw env dumps), slice toggles, scrubbed serializer
├── safety/            # Review/Auto/Turbo engine, recursive wrapper unwrapping, canonical path containment,
│                      # step circuit breaker, loop detector, non-bypassable catastrophic gate
├── exec/              # Structured AI command runner (-EncodedCommand on Win, bash -c on Linux, tree timeouts)
│                      # + interactive PTY session (portable-pty + alacritty_terminal + ESC[6n DSR/ColorRequest)
├── tools/             # Compact 5-tool core: run_command, read_file, atomic write_file, list_dir, search_knowledge
├── agent/             # Multi-turn AgentRunner state machine, paired tool refusals, CancellationToken
└── ui/                # Top bar, sidebar, chat workspace, custom egui terminal grid, settings/device/rules/logs drawers
```

---

## 3. SQLite Schema & Invariants (`user_version = 1`)

- **Connection PRAGMAs:** `foreign_keys = ON`, `journal_mode = WAL`, `synchronous = NORMAL`, `busy_timeout = 5000`.
- **Tables:**
  1. `profiles`: UUID `id`, unique `name`, editable `base_url`, `auth_bearer_token`, `custom_headers_json`, `default_model`, `safety_mode` (`Review` | `Auto` | `Turbo`), `system_prompt`, `ollama_options_json`, `device_slices_json`.
  2. `threads`: `id`, `profile_id` (`ON DELETE CASCADE`), `title`, `model_override`.
  3. `messages`: `id`, `thread_id` (`ON DELETE CASCADE`), monotonic `seq` allocated under `BEGIN IMMEDIATE`, `role` (`system` | `user` | `assistant` | `tool`), scrubbed `content`, `thinking`, `tool_calls_json`, `tool_name`, `tool_call_id`, `token_estimate`.
  4. `attachments`: `id`, `message_id` (`ON DELETE CASCADE`), `sha256`, `mime_type`, `original_name`, `width`, `height`, `byte_size`, `rel_path` (`<data_dir>/attachments/<sha256[0..2]>/<sha256>.<ext>`).
  5. `command_logs`: immutable audit table (`BEFORE DELETE` abort trigger + `BEFORE UPDATE` abort trigger allowing only FK `ON DELETE SET NULL` on `thread_id`/`message_id`) recording `channel` (`ai_runner` | `interactive_pty_bridge`), `safety_mode`, `decision`, scrubbed `command`, `cwd`, `exit_code`, `timed_out`, `duration_ms`, scrubbed/ANSI-stripped `stdout_excerpt` & `stderr_excerpt`.
  6. `knowledge_entries` + `knowledge_fts` (FTS5 external-content table with `porter unicode61` tokenizer and insert/delete/update triggers): `scope` (`Global` | `Profile` | `OS:Windows` | `OS:Linux`), `mode` (`always_on` | `on_demand`), `slug`, `tags`, `content`, `token_estimate`, `enabled`.

---

## 4. Sequential Milestones (`M1`..`M8`)

1. **M1 — Crate Skeleton, Configuration, Implementation Plan Doc, and CI:** Toolchain config, `Cargo.toml`, `AppPaths`, CLI/headless smoke stub, `.github/workflows/ci.yml`.
2. **M2 — Secret Redaction & SQLite Persistence + Knowledge FTS5:** `src/redaction.rs`, `src/storage/*`, `tests/storage_tests.rs`.
3. **M3 — Device Awareness & Redacted Context Injection:** `src/device/*` with unit tests.
4. **M4 — Remote Ollama Client, Settings & Vision Pipeline:** `src/ollama/*`, `tests/ollama_mock_tests.rs`, `tests/live_smoke_tests.rs`.
5. **M5 — Client-Side Safety Engine (`Review`/`Auto`/`Turbo`):** `src/safety/*`, `tests/safety_tests.rs`.
6. **M6 — Dual-Channel Terminal Execution (`Runner` + `PTY`):** `src/exec/*`, `tests/exec_tests.rs`.
7. **M7 — 5-Tool Core & Multi-Turn Agent Loop:** `src/tools/*`, `src/agent/*`, `tests/agent_loop_tests.rs`.
8. **M8 — Native `eframe`/`egui` GUI & Cross-Platform Release Verification:** `src/ui/*`, full `src/main.rs` wiring, Windows & Linux CI verification, independent audit against `concepts_brief.md`.
