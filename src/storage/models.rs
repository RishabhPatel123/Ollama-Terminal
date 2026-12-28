use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

use anyhow::bail;
use serde::{Deserialize, Serialize};

/// Safety posture controlling approval gates and automation limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum SafetyMode {
    #[default]
    Review,
    Auto,
    Turbo,
}

impl SafetyMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Review => "Review",
            Self::Auto => "Auto",
            Self::Turbo => "Turbo",
        }
    }
}

impl fmt::Display for SafetyMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SafetyMode {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "Review" => Ok(Self::Review),
            "Auto" => Ok(Self::Auto),
            "Turbo" => Ok(Self::Turbo),
            other => bail!("invalid safety_mode: {other}"),
        }
    }
}

/// Message role stored in `messages.role`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MessageRole {
    System,
    User,
    Assistant,
    Tool,
}

impl MessageRole {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

impl fmt::Display for MessageRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for MessageRole {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "system" => Ok(Self::System),
            "user" => Ok(Self::User),
            "assistant" => Ok(Self::Assistant),
            "tool" => Ok(Self::Tool),
            other => bail!("invalid message role: {other}"),
        }
    }
}

/// Execution channel recorded in `command_logs.channel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CommandChannel {
    AiRunner,
    InteractivePtyBridge,
}

impl CommandChannel {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AiRunner => "ai_runner",
            Self::InteractivePtyBridge => "interactive_pty_bridge",
        }
    }
}

impl fmt::Display for CommandChannel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for CommandChannel {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "ai_runner" => Ok(Self::AiRunner),
            "interactive_pty_bridge" => Ok(Self::InteractivePtyBridge),
            other => bail!("invalid command_logs channel: {other}"),
        }
    }
}

/// Safety decision recorded in `command_logs.decision`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CommandDecision {
    AutoApproved,
    UserApproved,
    UserEditedApproved,
    Rejected,
    BlockedCatastrophic,
}

impl CommandDecision {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AutoApproved => "auto_approved",
            Self::UserApproved => "user_approved",
            Self::UserEditedApproved => "user_edited_approved",
            Self::Rejected => "rejected",
            Self::BlockedCatastrophic => "blocked_catastrophic",
        }
    }
}

impl fmt::Display for CommandDecision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for CommandDecision {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "auto_approved" => Ok(Self::AutoApproved),
            "user_approved" => Ok(Self::UserApproved),
            "user_edited_approved" => Ok(Self::UserEditedApproved),
            "rejected" => Ok(Self::Rejected),
            "blocked_catastrophic" => Ok(Self::BlockedCatastrophic),
            other => bail!("invalid command_logs decision: {other}"),
        }
    }
}

/// Knowledge visibility scope (`Global`, `Profile`, `OS:Windows`, `OS:Linux`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KnowledgeScope {
    Global,
    Profile,
    OsWindows,
    OsLinux,
}

impl KnowledgeScope {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Global => "Global",
            Self::Profile => "Profile",
            Self::OsWindows => "OS:Windows",
            Self::OsLinux => "OS:Linux",
        }
    }

    /// Return the OS scope corresponding to the compiled host target.
    pub const fn current_os() -> Self {
        #[cfg(target_os = "windows")]
        {
            Self::OsWindows
        }
        #[cfg(not(target_os = "windows"))]
        {
            Self::OsLinux
        }
    }
}

impl fmt::Display for KnowledgeScope {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for KnowledgeScope {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "Global" => Ok(Self::Global),
            "Profile" => Ok(Self::Profile),
            "OS:Windows" => Ok(Self::OsWindows),
            "OS:Linux" => Ok(Self::OsLinux),
            other => bail!("invalid knowledge scope: {other}"),
        }
    }
}

/// Knowledge injection mode (`always_on` or `on_demand`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KnowledgeMode {
    AlwaysOn,
    OnDemand,
}

impl KnowledgeMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AlwaysOn => "always_on",
            Self::OnDemand => "on_demand",
        }
    }
}

impl fmt::Display for KnowledgeMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for KnowledgeMode {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "always_on" => Ok(Self::AlwaysOn),
            "on_demand" => Ok(Self::OnDemand),
            other => bail!("invalid knowledge mode: {other}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Profile {
    pub id: String,
    pub name: String,
    pub base_url: String,
    pub auth_bearer_token: Option<String>,
    pub custom_headers_json: String,
    pub default_model: String,
    pub safety_mode: SafetyMode,
    pub system_prompt: String,
    pub ollama_options_json: String,
    pub device_slices_json: String,
    pub created_at: i64,
    pub updated_at: i64,
}

impl Profile {
    /// Collect dynamic secrets configured on this profile (`auth_bearer_token` and
    /// `custom_headers_json` values with length >= 4) for secret scrubbing.
    pub fn dynamic_secrets(&self) -> Vec<String> {
        let mut secrets = Vec::new();
        if let Some(tok) = &self.auth_bearer_token {
            let trimmed = tok.trim();
            if trimmed.len() >= 4 {
                secrets.push(trimmed.to_string());
            }
        }
        if let Ok(headers) =
            serde_json::from_str::<BTreeMap<String, String>>(&self.custom_headers_json)
        {
            for val in headers.into_values() {
                let trimmed = val.trim();
                if trimmed.len() >= 4 {
                    secrets.push(trimmed.to_string());
                }
            }
        }
        secrets
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NewProfile {
    pub name: String,
    pub base_url: String,
    pub auth_bearer_token: Option<String>,
    pub custom_headers_json: String,
    pub default_model: String,
    pub safety_mode: SafetyMode,
    pub system_prompt: String,
    pub ollama_options_json: String,
    pub device_slices_json: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Thread {
    pub id: String,
    pub profile_id: String,
    pub title: String,
    pub model_override: Option<String>,
    pub compacted_summary: Option<String>,
    pub compacted_until_seq: i64,
    pub compacted_token_estimate: i64,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Message {
    pub id: String,
    pub thread_id: String,
    pub seq: i64,
    pub role: MessageRole,
    pub content: String,
    pub thinking: Option<String>,
    pub tool_calls_json: Option<String>,
    pub tool_name: Option<String>,
    pub tool_call_id: Option<String>,
    pub token_estimate: i64,
    pub created_at: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewMessage {
    pub thread_id: String,
    pub role: MessageRole,
    pub content: String,
    pub thinking: Option<String>,
    pub tool_calls_json: Option<String>,
    pub tool_name: Option<String>,
    pub tool_call_id: Option<String>,
    pub token_estimate: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Attachment {
    pub id: String,
    pub message_id: Option<String>,
    pub sha256: String,
    pub mime_type: String,
    pub original_name: String,
    pub width: i64,
    pub height: i64,
    pub byte_size: i64,
    pub rel_path: String,
    pub created_at: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewAttachment {
    pub message_id: Option<String>,
    pub mime_type: String,
    pub original_name: String,
    pub width: i64,
    pub height: i64,
    pub ext: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandLog {
    pub id: String,
    pub thread_id: Option<String>,
    pub message_id: Option<String>,
    pub channel: CommandChannel,
    pub safety_mode: SafetyMode,
    pub decision: CommandDecision,
    pub command: String,
    pub cwd: String,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub duration_ms: i64,
    pub stdout_excerpt: String,
    pub stderr_excerpt: String,
    pub created_at: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewCommandLog {
    pub thread_id: Option<String>,
    pub message_id: Option<String>,
    pub channel: CommandChannel,
    pub safety_mode: SafetyMode,
    pub decision: CommandDecision,
    pub command: String,
    pub cwd: String,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub duration_ms: i64,
    pub stdout_excerpt: String,
    pub stderr_excerpt: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CommandLogFilter {
    pub thread_id: Option<String>,
    pub channel: Option<CommandChannel>,
    pub decision: Option<CommandDecision>,
    pub search_text: Option<String>,
    pub limit: Option<usize>,
    pub offset: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KnowledgeEntry {
    pub id: String,
    pub title: String,
    pub slug: String,
    pub scope: KnowledgeScope,
    pub profile_id: Option<String>,
    pub mode: KnowledgeMode,
    pub tags: String,
    pub content: String,
    pub token_estimate: i64,
    pub enabled: bool,
    pub created_at: i64,
    pub updated_at: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewKnowledgeEntry {
    pub title: String,
    pub slug: String,
    pub scope: KnowledgeScope,
    pub profile_id: Option<String>,
    pub mode: KnowledgeMode,
    pub tags: String,
    pub content: String,
    pub enabled: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpdateKnowledgeEntry {
    pub id: String,
    pub title: String,
    pub slug: String,
    pub scope: KnowledgeScope,
    pub profile_id: Option<String>,
    pub mode: KnowledgeMode,
    pub tags: String,
    pub content: String,
    pub enabled: bool,
}
