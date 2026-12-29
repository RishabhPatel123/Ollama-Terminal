pub mod command_tool;
pub mod fs_tools;
pub mod job_tool;
pub mod knowledge_tool;

use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

use crate::exec::runner::CommandRunner;
use crate::exec::{CommandOutput, JobManager, ShellKind};
use crate::ollama::budget::estimate_text_tokens;
use crate::ollama::types::{OllamaToolCall, OllamaToolDefinition};
use crate::redaction;
use crate::safety::ToolAction;
use crate::storage::Database;

use command_tool::{execute_run_command, resolve_command_cwd, RunCommandArgs};
use fs_tools::{
    execute_edit_file, execute_list_dir, execute_read_file, execute_search_files,
    execute_write_file, preview_edit_diff, preview_write_diff, resolve_tool_path, EditFileArgs,
    ListDirArgs, ReadFileArgs, SearchFilesArgs, WriteDiffPreview, WriteFileArgs, WriteMode,
};
use job_tool::{execute_manage_job, ManageJobArgs};
use knowledge_tool::{execute_search_knowledge, SearchKnowledgeArgs};

pub const TOOL_RUN_COMMAND: &str = "run_command";
pub const TOOL_READ_FILE: &str = "read_file";
pub const TOOL_WRITE_FILE: &str = "write_file";
pub const TOOL_EDIT_FILE: &str = "edit_file";
pub const TOOL_LIST_DIR: &str = "list_dir";
pub const TOOL_SEARCH_FILES: &str = "search_files";
pub const TOOL_SEARCH_KNOWLEDGE: &str = "search_knowledge";
pub const TOOL_MANAGE_JOB: &str = "manage_job";

/// Registry providing flat JSON tool schemas tuned for 9B+ tool-calling reliability.
#[derive(Debug, Clone, Copy, Default)]
pub struct ToolRegistry;

impl ToolRegistry {
    /// Return the 8 flat tool definitions (`run_command`, `read_file`, `write_file`,
    /// `edit_file`, `list_dir`, `search_files`, `search_knowledge`, `manage_job`).
    pub fn tool_definitions() -> Vec<OllamaToolDefinition> {
        vec![
            OllamaToolDefinition::function(
                TOOL_RUN_COMMAND,
                "Execute a non-interactive local shell command. Set background=true for long/unbounded tasks (builds, brute-force/cracking, servers) and monitor via manage_job.",
                json!({
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "Shell command to execute non-interactively."
                        },
                        "cwd": {
                            "type": "string",
                            "description": "Optional working directory path."
                        },
                        "timeout_secs": {
                            "type": "integer",
                            "description": "Optional timeout in seconds for foreground commands (default 30, clamped [1, 300])."
                        },
                        "background": {
                            "type": "boolean",
                            "description": "Set true to launch as a detached background job without the 300s timeout, returning a job_id."
                        }
                    },
                    "required": ["command"]
                }),
            ),
            OllamaToolDefinition::function(
                TOOL_READ_FILE,
                "Read UTF-8 text from a local file with bounded line range.",
                json!({
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Path to the file to read."
                        },
                        "start_line": {
                            "type": "integer",
                            "description": "Optional 1-indexed starting line number."
                        },
                        "max_lines": {
                            "type": "integer",
                            "description": "Optional maximum lines to read (default 200, max 500)."
                        }
                    },
                    "required": ["path"]
                }),
            ),
            OllamaToolDefinition::function(
                TOOL_WRITE_FILE,
                "Write or append UTF-8 text to a local file, creating parent directories if needed. Prefer edit_file for modifying existing files.",
                json!({
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Destination file path."
                        },
                        "content": {
                            "type": "string",
                            "description": "UTF-8 text content to write."
                        },
                        "mode": {
                            "type": "string",
                            "enum": ["overwrite", "append"],
                            "description": "Write mode: 'overwrite' (default) or 'append'."
                        }
                    },
                    "required": ["path", "content"]
                }),
            ),
            OllamaToolDefinition::function(
                TOOL_EDIT_FILE,
                "Surgically replace exact text inside an existing UTF-8 file without rewriting the whole file.",
                json!({
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Target file path."
                        },
                        "old_text": {
                            "type": "string",
                            "description": "Exact existing text to replace (must match uniquely unless replace_all=true)."
                        },
                        "new_text": {
                            "type": "string",
                            "description": "Replacement UTF-8 text (empty string deletes old_text)."
                        },
                        "replace_all": {
                            "type": "boolean",
                            "description": "Optional flag to replace every occurrence (default false)."
                        }
                    },
                    "required": ["path", "old_text", "new_text"]
                }),
            ),
            OllamaToolDefinition::function(
                TOOL_LIST_DIR,
                "List files and directories at a local path (non-recursive by default, bounded entries).",
                json!({
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Directory path to list."
                        },
                        "max_entries": {
                            "type": "integer",
                            "description": "Optional maximum entries to return (default 100, max 300)."
                        },
                        "include_hidden": {
                            "type": "boolean",
                            "description": "Optional flag to include dotfiles/hidden entries (default false)."
                        }
                    },
                    "required": ["path"]
                }),
            ),
            OllamaToolDefinition::function(
                TOOL_SEARCH_FILES,
                "Search UTF-8 workspace files recursively for a text or regex pattern, returning path:line matches.",
                json!({
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Literal text (case-insensitive) or regex pattern to find."
                        },
                        "path": {
                            "type": "string",
                            "description": "Optional root directory or file path (default '.')."
                        },
                        "regex": {
                            "type": "boolean",
                            "description": "Optional flag to interpret query as a regular expression (default false)."
                        },
                        "max_results": {
                            "type": "integer",
                            "description": "Optional max matching lines to return (default 50, max 200)."
                        }
                    },
                    "required": ["query"]
                }),
            ),
            OllamaToolDefinition::function(
                TOOL_SEARCH_KNOWLEDGE,
                "Search user-saved local rules, CLI syntax notes, and runbooks by keywords.",
                json!({
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Keyword query to match against local knowledge notes."
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Optional max results to return (default 5, max 10)."
                        }
                    },
                    "required": ["query"]
                }),
            ),
            OllamaToolDefinition::function(
                TOOL_MANAGE_JOB,
                "List, wait for, read tail output of, or stop background commands launched with run_command(background=true).",
                json!({
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["list", "status", "tail", "wait", "stop"],
                            "description": "Operation to perform on background jobs."
                        },
                        "job_id": {
                            "type": "string",
                            "description": "Target job ID (e.g. 'job_1'); required for status, tail, wait, stop."
                        },
                        "wait_secs": {
                            "type": "integer",
                            "description": "Seconds to wait for completion on action='wait' (default 10, max 60)."
                        },
                        "tail_lines": {
                            "type": "integer",
                            "description": "Number of output lines to return (default 60, max 150)."
                        }
                    },
                    "required": ["action"]
                }),
            ),
        ]
    }

    /// Estimate the prompt token footprint of the 5 tool schemas for `ContextBudgetInput`.
    pub fn schema_token_estimate() -> u32 {
        let serialized = serde_json::to_string(&Self::tool_definitions()).unwrap_or_default();
        estimate_text_tokens(&serialized)
    }
}

/// Validated, strongly typed tool invocation parsed from an [`OllamaToolCall`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedToolCall {
    RunCommand(RunCommandArgs),
    ReadFile(ReadFileArgs),
    WriteFile(WriteFileArgs),
    EditFile(EditFileArgs),
    ListDir(ListDirArgs),
    SearchFiles(SearchFilesArgs),
    SearchKnowledge(SearchKnowledgeArgs),
    ManageJob(ManageJobArgs),
}

impl ParsedToolCall {
    pub fn tool_name(&self) -> &'static str {
        match self {
            Self::RunCommand(_) => TOOL_RUN_COMMAND,
            Self::ReadFile(_) => TOOL_READ_FILE,
            Self::WriteFile(_) => TOOL_WRITE_FILE,
            Self::EditFile(_) => TOOL_EDIT_FILE,
            Self::ListDir(_) => TOOL_LIST_DIR,
            Self::SearchFiles(_) => TOOL_SEARCH_FILES,
            Self::SearchKnowledge(_) => TOOL_SEARCH_KNOWLEDGE,
            Self::ManageJob(_) => TOOL_MANAGE_JOB,
        }
    }

    /// Convert to [`ToolAction`] for client-side [`crate::safety::SafetyEngine`] evaluation.
    pub fn to_safety_action(&self, default_cwd: &Path) -> ToolAction {
        match self {
            Self::RunCommand(args) => ToolAction::RunCommand {
                command: args.command.clone(),
                cwd: resolve_command_cwd(args.cwd.as_deref(), default_cwd),
            },
            Self::ReadFile(args) => ToolAction::ReadFile {
                path: resolve_tool_path(&args.path, default_cwd)
                    .unwrap_or_else(|_| PathBuf::from(&args.path)),
            },
            Self::WriteFile(args) => ToolAction::WriteFile {
                path: resolve_tool_path(&args.path, default_cwd)
                    .unwrap_or_else(|_| PathBuf::from(&args.path)),
                cwd: default_cwd.to_path_buf(),
            },
            Self::EditFile(args) => ToolAction::WriteFile {
                path: resolve_tool_path(&args.path, default_cwd)
                    .unwrap_or_else(|_| PathBuf::from(&args.path)),
                cwd: default_cwd.to_path_buf(),
            },
            Self::ListDir(args) => ToolAction::ListDir {
                path: resolve_tool_path(&args.path, default_cwd)
                    .unwrap_or_else(|_| PathBuf::from(&args.path)),
            },
            Self::SearchFiles(args) => ToolAction::ListDir {
                path: resolve_tool_path(args.path.as_deref().unwrap_or("."), default_cwd)
                    .unwrap_or_else(|_| default_cwd.to_path_buf()),
            },
            Self::SearchKnowledge(args) => ToolAction::SearchKnowledge {
                query: args.query.clone(),
            },
            Self::ManageJob(args) => ToolAction::ManageJob {
                action: args.action.as_str().to_string(),
                job_id: args.job_id.clone(),
                read_only: args.action.is_read_only(),
            },
        }
    }

    /// Produce a concise diff preview when `self` is a `write_file` or `edit_file` call.
    pub fn write_diff_preview(&self, default_cwd: &Path) -> Option<WriteDiffPreview> {
        match self {
            Self::WriteFile(args) => preview_write_diff(args, default_cwd).ok(),
            Self::EditFile(args) => preview_edit_diff(args, default_cwd).ok(),
            _ => None,
        }
    }
}

/// Execution context passed to [`ToolDispatcher::execute`].
#[derive(Debug, Clone)]
pub struct ToolExecutionContext {
    pub cwd: PathBuf,
    pub active_profile_id: String,
    pub dynamic_secrets: Vec<String>,
}

/// Secret-scrubbed result returned by [`ToolDispatcher::execute`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolExecutionResult {
    pub tool_name: &'static str,
    pub success: bool,
    pub cancelled: bool,
    /// Scrubbed text returned to the LLM as the `tool` role message content.
    pub output: String,
    /// Optional structured command outcome when `tool_name == "run_command"`.
    pub command_output: Option<CommandOutput>,
    /// Resolved working directory (for `run_command` or `write_file` audit logs).
    pub resolved_cwd: PathBuf,
}

/// Dispatcher validating, executing, and secret-scrubbing the core tools.
#[derive(Debug, Clone)]
pub struct ToolDispatcher {
    db: Database,
    runner: CommandRunner,
    jobs: JobManager,
}

impl ToolDispatcher {
    pub fn new(db: Database) -> Self {
        Self {
            db,
            runner: CommandRunner::new(),
            jobs: JobManager::new(),
        }
    }

    pub fn with_jobs(db: Database, jobs: JobManager) -> Self {
        Self {
            db,
            runner: CommandRunner::new(),
            jobs,
        }
    }

    pub fn with_runner(db: Database, runner: CommandRunner) -> Self {
        Self {
            db,
            runner,
            jobs: JobManager::new(),
        }
    }

    pub fn jobs(&self) -> &JobManager {
        &self.jobs
    }

    /// Parse and validate an [`OllamaToolCall`] against the 5 flat tool schemas.
    /// Returns an `Err(message)` suitable for emitting as a paired `tool` error message
    /// so smaller 9B models can self-correct.
    pub fn parse_tool_call(&self, call: &OllamaToolCall) -> Result<ParsedToolCall, String> {
        let name = call.function.name.trim();
        let args = normalize_arguments_value(&call.function.arguments)?;

        match name {
            TOOL_RUN_COMMAND => {
                let parsed: RunCommandArgs = serde_json::from_value(args)
                    .map_err(|e| format!("invalid arguments for 'run_command': {e}"))?;
                if parsed.command.trim().is_empty() {
                    return Err("invalid arguments for 'run_command': 'command' cannot be empty".into());
                }
                Ok(ParsedToolCall::RunCommand(parsed))
            }
            TOOL_READ_FILE => {
                let parsed: ReadFileArgs = serde_json::from_value(args)
                    .map_err(|e| format!("invalid arguments for 'read_file': {e}"))?;
                if parsed.path.trim().is_empty() {
                    return Err("invalid arguments for 'read_file': 'path' cannot be empty".into());
                }
                Ok(ParsedToolCall::ReadFile(parsed))
            }
            TOOL_WRITE_FILE => {
                let parsed: WriteFileArgs = serde_json::from_value(args)
                    .map_err(|e| format!("invalid arguments for 'write_file': {e}"))?;
                if parsed.path.trim().is_empty() {
                    return Err("invalid arguments for 'write_file': 'path' cannot be empty".into());
                }
                WriteMode::parse(parsed.mode.as_deref())
                    .map_err(|e| format!("invalid arguments for 'write_file': {e}"))?;
                Ok(ParsedToolCall::WriteFile(parsed))
            }
            TOOL_EDIT_FILE => {
                let parsed: EditFileArgs = serde_json::from_value(args)
                    .map_err(|e| format!("invalid arguments for 'edit_file': {e}"))?;
                if parsed.path.trim().is_empty() {
                    return Err("invalid arguments for 'edit_file': 'path' cannot be empty".into());
                }
                if parsed.old_text.is_empty() {
                    return Err("invalid arguments for 'edit_file': 'old_text' cannot be empty".into());
                }
                Ok(ParsedToolCall::EditFile(parsed))
            }
            TOOL_LIST_DIR => {
                let parsed: ListDirArgs = serde_json::from_value(args)
                    .map_err(|e| format!("invalid arguments for 'list_dir': {e}"))?;
                if parsed.path.trim().is_empty() {
                    return Err("invalid arguments for 'list_dir': 'path' cannot be empty".into());
                }
                Ok(ParsedToolCall::ListDir(parsed))
            }
            TOOL_SEARCH_FILES => {
                let parsed: SearchFilesArgs = serde_json::from_value(args)
                    .map_err(|e| format!("invalid arguments for 'search_files': {e}"))?;
                if parsed.query.trim().is_empty() {
                    return Err("invalid arguments for 'search_files': 'query' cannot be empty".into());
                }
                Ok(ParsedToolCall::SearchFiles(parsed))
            }
            TOOL_SEARCH_KNOWLEDGE => {
                let parsed: SearchKnowledgeArgs = serde_json::from_value(args)
                    .map_err(|e| format!("invalid arguments for 'search_knowledge': {e}"))?;
                if parsed.query.trim().is_empty() {
                    return Err(
                        "invalid arguments for 'search_knowledge': 'query' cannot be empty".into(),
                    );
                }
                Ok(ParsedToolCall::SearchKnowledge(parsed))
            }
            TOOL_MANAGE_JOB => {
                let parsed: ManageJobArgs = serde_json::from_value(args)
                    .map_err(|e| format!("invalid arguments for 'manage_job': {e}"))?;
                Ok(ParsedToolCall::ManageJob(parsed))
            }
            other => Err(format!(
                "unknown tool '{other}'. Available tools: run_command, read_file, write_file, edit_file, list_dir, search_files, search_knowledge, manage_job"
            )),
        }
    }

    /// Execute a validated [`ParsedToolCall`] and scrub all outputs with
    /// [`redaction::scrub_with_secrets`] before returning.
    pub async fn execute(
        &self,
        parsed: &ParsedToolCall,
        ctx: &ToolExecutionContext,
        cancel: CancellationToken,
    ) -> ToolExecutionResult {
        let secret_refs: Vec<&str> = ctx.dynamic_secrets.iter().map(String::as_str).collect();
        let scrub = |text: &str| redaction::scrub_with_secrets(text, &secret_refs);

        match parsed {
            ParsedToolCall::RunCommand(args) => {
                if args.background {
                    let resolved_cwd = resolve_command_cwd(args.cwd.as_deref(), &ctx.cwd);
                    match self.jobs.spawn(&args.command, &resolved_cwd, ShellKind::Auto) {
                        Ok(snap) => ToolExecutionResult {
                            tool_name: TOOL_RUN_COMMAND,
                            success: true,
                            cancelled: false,
                            output: scrub(&format!(
                                "{}\n\nBackground job launched. Use manage_job(action=\"wait\", job_id=\"{}\", wait_secs=10) or manage_job(action=\"tail\", job_id=\"{}\") to monitor progress.",
                                snap.format_summary(),
                                snap.id,
                                snap.id
                            )),
                            command_output: None,
                            resolved_cwd,
                        },
                        Err(err) => ToolExecutionResult {
                            tool_name: TOOL_RUN_COMMAND,
                            success: false,
                            cancelled: false,
                            output: scrub(&format!("Error spawning background job: {err:#}")),
                            command_output: None,
                            resolved_cwd,
                        },
                    }
                } else {
                    match execute_run_command(&self.runner, args, &ctx.cwd, cancel).await {
                        Ok(res) => {
                            let mut cmd_out = res.output;
                            cmd_out.stdout = scrub(&cmd_out.stdout);
                            cmd_out.stderr = scrub(&cmd_out.stderr);
                            let cancelled = cmd_out.cancelled;
                            let success =
                                !cancelled && !cmd_out.timed_out && cmd_out.exit_code == Some(0);
                            ToolExecutionResult {
                                tool_name: TOOL_RUN_COMMAND,
                                success,
                                cancelled,
                                output: scrub(&res.formatted_output),
                                command_output: Some(cmd_out),
                                resolved_cwd: res.resolved_cwd,
                            }
                        }
                        Err(err) => ToolExecutionResult {
                            tool_name: TOOL_RUN_COMMAND,
                            success: false,
                            cancelled: false,
                            output: scrub(&format!("Error executing run_command: {err:#}")),
                            command_output: None,
                            resolved_cwd: resolve_command_cwd(args.cwd.as_deref(), &ctx.cwd),
                        },
                    }
                }
            }

            ParsedToolCall::ReadFile(args) => {
                let args_clone = args.clone();
                let cwd_clone = ctx.cwd.clone();
                let res = tokio::task::spawn_blocking(move || {
                    execute_read_file(&args_clone, &cwd_clone)
                })
                .await;
                match res {
                    Ok(Ok(text)) => ToolExecutionResult {
                        tool_name: TOOL_READ_FILE,
                        success: true,
                        cancelled: false,
                        output: scrub(&text),
                        command_output: None,
                        resolved_cwd: ctx.cwd.clone(),
                    },
                    Ok(Err(err)) => ToolExecutionResult {
                        tool_name: TOOL_READ_FILE,
                        success: false,
                        cancelled: false,
                        output: scrub(&format!("Error reading file: {err:#}")),
                        command_output: None,
                        resolved_cwd: ctx.cwd.clone(),
                    },
                    Err(join_err) => ToolExecutionResult {
                        tool_name: TOOL_READ_FILE,
                        success: false,
                        cancelled: false,
                        output: scrub(&format!("Error reading file: {join_err}")),
                        command_output: None,
                        resolved_cwd: ctx.cwd.clone(),
                    },
                }
            }

            ParsedToolCall::WriteFile(args) => {
                let args_clone = args.clone();
                let cwd_clone = ctx.cwd.clone();
                let res = tokio::task::spawn_blocking(move || {
                    execute_write_file(&args_clone, &cwd_clone)
                })
                .await;
                match res {
                    Ok(Ok(text)) => ToolExecutionResult {
                        tool_name: TOOL_WRITE_FILE,
                        success: true,
                        cancelled: false,
                        output: scrub(&text),
                        command_output: None,
                        resolved_cwd: ctx.cwd.clone(),
                    },
                    Ok(Err(err)) => ToolExecutionResult {
                        tool_name: TOOL_WRITE_FILE,
                        success: false,
                        cancelled: false,
                        output: scrub(&format!("Error writing file: {err:#}")),
                        command_output: None,
                        resolved_cwd: ctx.cwd.clone(),
                    },
                    Err(join_err) => ToolExecutionResult {
                        tool_name: TOOL_WRITE_FILE,
                        success: false,
                        cancelled: false,
                        output: scrub(&format!("Error writing file: {join_err}")),
                        command_output: None,
                        resolved_cwd: ctx.cwd.clone(),
                    },
                }
            }

            ParsedToolCall::EditFile(args) => {
                let args_clone = args.clone();
                let cwd_clone = ctx.cwd.clone();
                let res = tokio::task::spawn_blocking(move || {
                    execute_edit_file(&args_clone, &cwd_clone)
                })
                .await;
                match res {
                    Ok(Ok(text)) => ToolExecutionResult {
                        tool_name: TOOL_EDIT_FILE,
                        success: true,
                        cancelled: false,
                        output: scrub(&text),
                        command_output: None,
                        resolved_cwd: ctx.cwd.clone(),
                    },
                    Ok(Err(err)) => ToolExecutionResult {
                        tool_name: TOOL_EDIT_FILE,
                        success: false,
                        cancelled: false,
                        output: scrub(&format!("Error editing file: {err:#}")),
                        command_output: None,
                        resolved_cwd: ctx.cwd.clone(),
                    },
                    Err(join_err) => ToolExecutionResult {
                        tool_name: TOOL_EDIT_FILE,
                        success: false,
                        cancelled: false,
                        output: scrub(&format!("Error editing file: {join_err}")),
                        command_output: None,
                        resolved_cwd: ctx.cwd.clone(),
                    },
                }
            }

            ParsedToolCall::ListDir(args) => {
                let args_clone = args.clone();
                let cwd_clone = ctx.cwd.clone();
                let res = tokio::task::spawn_blocking(move || {
                    execute_list_dir(&args_clone, &cwd_clone)
                })
                .await;
                match res {
                    Ok(Ok(text)) => ToolExecutionResult {
                        tool_name: TOOL_LIST_DIR,
                        success: true,
                        cancelled: false,
                        output: scrub(&text),
                        command_output: None,
                        resolved_cwd: ctx.cwd.clone(),
                    },
                    Ok(Err(err)) => ToolExecutionResult {
                        tool_name: TOOL_LIST_DIR,
                        success: false,
                        cancelled: false,
                        output: scrub(&format!("Error listing directory: {err:#}")),
                        command_output: None,
                        resolved_cwd: ctx.cwd.clone(),
                    },
                    Err(join_err) => ToolExecutionResult {
                        tool_name: TOOL_LIST_DIR,
                        success: false,
                        cancelled: false,
                        output: scrub(&format!("Error listing directory: {join_err}")),
                        command_output: None,
                        resolved_cwd: ctx.cwd.clone(),
                    },
                }
            }

            ParsedToolCall::SearchFiles(args) => {
                let args_clone = args.clone();
                let cwd_clone = ctx.cwd.clone();
                let res = tokio::task::spawn_blocking(move || {
                    execute_search_files(&args_clone, &cwd_clone)
                })
                .await;
                match res {
                    Ok(Ok(text)) => ToolExecutionResult {
                        tool_name: TOOL_SEARCH_FILES,
                        success: true,
                        cancelled: false,
                        output: scrub(&text),
                        command_output: None,
                        resolved_cwd: ctx.cwd.clone(),
                    },
                    Ok(Err(err)) => ToolExecutionResult {
                        tool_name: TOOL_SEARCH_FILES,
                        success: false,
                        cancelled: false,
                        output: scrub(&format!("Error searching files: {err:#}")),
                        command_output: None,
                        resolved_cwd: ctx.cwd.clone(),
                    },
                    Err(join_err) => ToolExecutionResult {
                        tool_name: TOOL_SEARCH_FILES,
                        success: false,
                        cancelled: false,
                        output: scrub(&format!("Error searching files: {join_err}")),
                        command_output: None,
                        resolved_cwd: ctx.cwd.clone(),
                    },
                }
            }

            ParsedToolCall::SearchKnowledge(args) => {
                match execute_search_knowledge(&self.db, args, &ctx.active_profile_id).await {
                    Ok(text) => ToolExecutionResult {
                        tool_name: TOOL_SEARCH_KNOWLEDGE,
                        success: true,
                        cancelled: false,
                        output: scrub(&text),
                        command_output: None,
                        resolved_cwd: ctx.cwd.clone(),
                    },
                    Err(err) => ToolExecutionResult {
                        tool_name: TOOL_SEARCH_KNOWLEDGE,
                        success: false,
                        cancelled: false,
                        output: scrub(&format!("Error searching knowledge: {err:#}")),
                        command_output: None,
                        resolved_cwd: ctx.cwd.clone(),
                    },
                }
            }

            ParsedToolCall::ManageJob(args) => {
                match execute_manage_job(&self.jobs, args, cancel).await {
                    Ok(text) => ToolExecutionResult {
                        tool_name: TOOL_MANAGE_JOB,
                        success: true,
                        cancelled: false,
                        output: scrub(&text),
                        command_output: None,
                        resolved_cwd: ctx.cwd.clone(),
                    },
                    Err(err) => ToolExecutionResult {
                        tool_name: TOOL_MANAGE_JOB,
                        success: false,
                        cancelled: false,
                        output: scrub(&format!("Error managing background job: {err:#}")),
                        command_output: None,
                        resolved_cwd: ctx.cwd.clone(),
                    },
                }
            }
        }
    }
}

fn normalize_arguments_value(raw: &Value) -> Result<Value, String> {
    match raw {
        Value::Object(_) => Ok(raw.clone()),
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Err("tool arguments must be a JSON object".into());
            }
            let parsed: Value = serde_json::from_str(trimmed)
                .map_err(|e| format!("tool arguments string is not valid JSON: {e}"))?;
            if parsed.is_object() {
                Ok(parsed)
            } else {
                Err("tool arguments must decode to a JSON object".into())
            }
        }
        other => Err(format!(
            "tool arguments must be a JSON object, got {other}"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ollama::types::OllamaToolCallFunction;

    #[test]
    fn registry_exposes_exact_eight_flat_tools() {
        let defs = ToolRegistry::tool_definitions();
        assert_eq!(defs.len(), 8);
        let names: Vec<&str> = defs.iter().map(|d| d.function.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "run_command",
                "read_file",
                "write_file",
                "edit_file",
                "list_dir",
                "search_files",
                "search_knowledge",
                "manage_job"
            ]
        );
        for def in &defs {
            assert_eq!(def.kind, "function");
            assert_eq!(def.function.parameters["type"], "object");
        }
        assert!(ToolRegistry::schema_token_estimate() > 50);
    }

    #[tokio::test]
    async fn dispatcher_scrubs_static_and_dynamic_secrets_from_read_file() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let secret_file = tmp.path().join("creds.txt");
        std::fs::write(
            &secret_file,
            "GITHUB=ghp_1234567890abcdef1234567890abcdef1234\nBEARER=dyn-secret-token-xyz\n",
        )
        .unwrap();

        let db = Database::open_in_memory(tmp.path().join("att")).expect("db");
        let dispatcher = ToolDispatcher::new(db);
        let call = OllamaToolCall {
            id: Some("call_1".into()),
            kind: Some("function".into()),
            function: OllamaToolCallFunction {
                name: "read_file".into(),
                arguments: json!({ "path": "creds.txt" }),
            },
        };
        let parsed = dispatcher.parse_tool_call(&call).expect("parse");
        let ctx = ToolExecutionContext {
            cwd: tmp.path().to_path_buf(),
            active_profile_id: "p1".into(),
            dynamic_secrets: vec!["dyn-secret-token-xyz".into()],
        };
        let res = dispatcher
            .execute(&parsed, &ctx, CancellationToken::new())
            .await;
        assert!(res.success);
        assert!(!res.output.contains("ghp_1234567890"));
        assert!(!res.output.contains("dyn-secret-token-xyz"));
        assert!(res.output.contains("[REDACTED]"));
        assert!(res.output.contains("[REDACTED_SECRET]"));
    }
}