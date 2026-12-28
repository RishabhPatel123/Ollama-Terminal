pub mod catastrophic;
pub mod classifier;

use std::collections::VecDeque;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub use crate::storage::models::SafetyMode;
pub use catastrophic::{detect_catastrophic, detect_catastrophic_path, CatastrophicMatch};
pub use classifier::{
    canonicalize_base, check_workspace_write_path, classify_command, decode_utf16le_base64,
    resolve_canonical_lexical, split_compound_segments, unwrap_command_layers,
    CommandClassification, PathContainment, RiskTier,
};

/// Client-side safety policy configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SafetyPolicyConfig {
    /// Whether `Auto` mode auto-approves workspace-safe `write_file` operations (default `true`).
    pub auto_workspace_writes: bool,
    /// Maximum consecutive automated tool steps allowed in `Turbo` mode before tripping the breaker (default `10`).
    pub max_turbo_steps: usize,
    /// Sliding window size for `LoopDetector` (default `8`).
    pub loop_window: usize,
    /// Identical-call repeat threshold in `LoopDetector` (default `3`).
    pub repeat_threshold: usize,
}

impl Default for SafetyPolicyConfig {
    fn default() -> Self {
        Self {
            auto_workspace_writes: true,
            max_turbo_steps: 10,
            loop_window: 8,
            repeat_threshold: 3,
        }
    }
}

/// Tool invocation evaluated by the client-side safety engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolAction {
    RunCommand { command: String, cwd: PathBuf },
    ReadFile { path: PathBuf },
    WriteFile { path: PathBuf, cwd: PathBuf },
    ListDir { path: PathBuf },
    SearchKnowledge { query: String },
    ManageJob { action: String, job_id: Option<String>, read_only: bool },
}

/// Decision returned by `SafetyEngine::evaluate`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SafetyDecision {
    AutoApprove,
    NeedsApproval {
        reason: String,
        risk: RiskTier,
        editable_command: Option<String>,
    },
    BreakCircuit {
        reason: String,
    },
    BlockCatastrophic {
        reason: String,
    },
}

/// Consecutive-step circuit breaker for `Turbo` mode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CircuitBreaker {
    pub max_turbo_steps: usize,
    pub consecutive_steps: usize,
}

impl Default for CircuitBreaker {
    fn default() -> Self {
        Self::new(10)
    }
}

impl CircuitBreaker {
    pub fn new(max_turbo_steps: usize) -> Self {
        Self {
            max_turbo_steps,
            consecutive_steps: 0,
        }
    }

    /// Attempt to consume one automated step; returns `Err` when `max_turbo_steps` is reached.
    pub fn try_step(&mut self) -> Result<(), String> {
        if self.consecutive_steps >= self.max_turbo_steps {
            return Err(format!(
                "Turbo circuit breaker tripped after {} consecutive automated steps",
                self.max_turbo_steps
            ));
        }
        self.consecutive_steps += 1;
        Ok(())
    }

    /// Grant additional automated steps (e.g. "Continue Turbo (+10 steps)").
    pub fn extend(&mut self, additional_steps: usize) {
        self.max_turbo_steps = self.max_turbo_steps.saturating_add(additional_steps);
    }

    /// Reset consecutive step count (e.g. on new user turn or mode switch).
    pub fn reset(&mut self) {
        self.consecutive_steps = 0;
    }

    pub fn remaining(&self) -> usize {
        self.max_turbo_steps.saturating_sub(self.consecutive_steps)
    }
}

/// Sliding-window loop detector catching identical repeats (`>= 3`) and `A-B-A-B` oscillation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopDetector {
    pub window_size: usize,
    pub repeat_threshold: usize,
    history: VecDeque<[u8; 32]>,
}

impl Default for LoopDetector {
    fn default() -> Self {
        Self::new(8, 3)
    }
}

impl LoopDetector {
    pub fn new(window_size: usize, repeat_threshold: usize) -> Self {
        Self {
            window_size: window_size.max(4),
            repeat_threshold: repeat_threshold.max(2),
            history: VecDeque::with_capacity(window_size.max(4)),
        }
    }

    /// Record a tool call's canonical hash and return `Some(reason)` if a loop is detected.
    pub fn record_and_check(&mut self, action: &ToolAction) -> Option<String> {
        let hash = canonical_action_hash(action);
        if self.history.len() >= self.window_size {
            self.history.pop_front();
        }
        self.history.push_back(hash);

        let repeat_count = self.history.iter().filter(|&&h| h == hash).count();
        if repeat_count >= self.repeat_threshold {
            return Some(format!(
                "Repeated identical tool call detected ({repeat_count} times in last {} calls)",
                self.history.len()
            ));
        }

        let len = self.history.len();
        if len >= 4
            && self.history[len - 1] == self.history[len - 3]
            && self.history[len - 2] == self.history[len - 4]
            && self.history[len - 1] != self.history[len - 2]
        {
            return Some("Oscillating tool loop detected (A-B-A-B)".to_string());
        }

        None
    }

    pub fn reset(&mut self) {
        self.history.clear();
    }

    pub fn len(&self) -> usize {
        self.history.len()
    }

    pub fn is_empty(&self) -> bool {
        self.history.is_empty()
    }
}

fn canonical_action_hash(action: &ToolAction) -> [u8; 32] {
    let mut hasher = Sha256::new();
    match action {
        ToolAction::RunCommand { command, cwd } => {
            hasher.update(b"run_command\0");
            hasher.update(collapse_whitespace(command).as_bytes());
            hasher.update(b"\0");
            hasher.update(normalize_hash_path(cwd).as_bytes());
        }
        ToolAction::ReadFile { path } => {
            hasher.update(b"read_file\0");
            hasher.update(normalize_hash_path(path).as_bytes());
        }
        ToolAction::WriteFile { path, cwd } => {
            hasher.update(b"write_file\0");
            hasher.update(normalize_hash_path(path).as_bytes());
            hasher.update(b"\0");
            hasher.update(normalize_hash_path(cwd).as_bytes());
        }
        ToolAction::ListDir { path } => {
            hasher.update(b"list_dir\0");
            hasher.update(normalize_hash_path(path).as_bytes());
        }
        ToolAction::SearchKnowledge { query } => {
            hasher.update(b"search_knowledge\0");
            hasher.update(collapse_whitespace(query).to_ascii_lowercase().as_bytes());
        }
        ToolAction::ManageJob { action, job_id, .. } => {
            hasher.update(b"manage_job\0");
            hasher.update(action.as_bytes());
            hasher.update(b"\0");
            hasher.update(job_id.as_deref().unwrap_or("").as_bytes());
        }
    }
    hasher.finalize().into()
}

fn collapse_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn normalize_hash_path(p: &Path) -> String {
    p.to_string_lossy().trim().replace('\\', "/")
}

/// Stateful client-side safety engine combining classifier, catastrophic gate,
/// workspace containment, circuit breaker, and loop detector.
#[derive(Debug, Clone)]
pub struct SafetyEngine {
    pub config: SafetyPolicyConfig,
    pub breaker: CircuitBreaker,
    pub loop_detector: LoopDetector,
}

impl Default for SafetyEngine {
    fn default() -> Self {
        Self::new(SafetyPolicyConfig::default())
    }
}

impl SafetyEngine {
    pub fn new(config: SafetyPolicyConfig) -> Self {
        let breaker = CircuitBreaker::new(config.max_turbo_steps);
        let loop_detector = LoopDetector::new(config.loop_window, config.repeat_threshold);
        Self {
            config,
            breaker,
            loop_detector,
        }
    }

    pub fn reset_turn(&mut self) {
        self.breaker.reset();
        self.loop_detector.reset();
    }

    /// Evaluate a tool action under the given `SafetyMode`.
    pub fn evaluate(&mut self, mode: SafetyMode, action: &ToolAction) -> SafetyDecision {
        Self::evaluate_with(
            &self.config,
            mode,
            action,
            &mut self.breaker,
            &mut self.loop_detector,
        )
    }

    /// Stateless-config evaluation helper accepting external `CircuitBreaker` and `LoopDetector`.
    pub fn evaluate_with(
        config: &SafetyPolicyConfig,
        mode: SafetyMode,
        action: &ToolAction,
        breaker: &mut CircuitBreaker,
        loop_detector: &mut LoopDetector,
    ) -> SafetyDecision {
        // 1. Non-bypassable catastrophic checks ALWAYS run first regardless of mode.
        match action {
            ToolAction::RunCommand { command, cwd } => {
                let class = classify_command(command, cwd);
                if let Some(cat) = class.catastrophic {
                    return SafetyDecision::BlockCatastrophic { reason: cat.reason };
                }
                if class.tier == RiskTier::Catastrophic {
                    return SafetyDecision::BlockCatastrophic {
                        reason: class.reasons.join("; "),
                    };
                }

                match mode {
                    SafetyMode::Review => {
                        let reason = if class.reasons.is_empty() {
                            format!("Review mode requires approval for command ({:?})", class.tier)
                        } else {
                            class.reasons.join("; ")
                        };
                        SafetyDecision::NeedsApproval {
                            reason,
                            risk: class.tier,
                            editable_command: Some(command.clone()),
                        }
                    }
                    SafetyMode::Auto => match class.tier {
                        RiskTier::ReadOnly => SafetyDecision::AutoApprove,
                        RiskTier::Mutating | RiskTier::Escalate => {
                            let reason = if class.reasons.is_empty() {
                                format!("Auto mode escalates {:?} command", class.tier)
                            } else {
                                class.reasons.join("; ")
                            };
                            SafetyDecision::NeedsApproval {
                                reason,
                                risk: class.tier,
                                editable_command: Some(command.clone()),
                            }
                        }
                        RiskTier::Catastrophic => SafetyDecision::BlockCatastrophic {
                            reason: class.reasons.join("; "),
                        },
                    },
                    SafetyMode::Turbo => {
                        if class.is_remote_piped_or_obfuscated {
                            let reason = if class.reasons.is_empty() {
                                "Turbo mode escalates remote-piped or obfuscated script execution"
                                    .to_string()
                            } else {
                                class.reasons.join("; ")
                            };
                            return SafetyDecision::NeedsApproval {
                                reason,
                                risk: RiskTier::Escalate,
                                editable_command: Some(command.clone()),
                            };
                        }
                        Self::check_turbo_breakers(action, breaker, loop_detector)
                    }
                }
            }

            ToolAction::WriteFile { path, cwd } => {
                let canon_cwd = canonicalize_base(cwd);
                let (resolved_target, _) = resolve_canonical_lexical(path, &canon_cwd);
                if let Some(cat) = detect_catastrophic_path(path)
                    .or_else(|| detect_catastrophic_path(&resolved_target))
                {
                    return SafetyDecision::BlockCatastrophic { reason: cat.reason };
                }

                let containment = check_workspace_write_path(path, cwd);
                match mode {
                    SafetyMode::Review => {
                        let (risk, reason) = match &containment {
                            PathContainment::InWorkspaceSafe => (
                                RiskTier::Mutating,
                                format!("Review mode requires approval to write '{}'", path.display()),
                            ),
                            PathContainment::InWorkspaceSensitive { reason }
                            | PathContainment::OutsideWorkspace { reason } => {
                                (RiskTier::Escalate, reason.clone())
                            }
                        };
                        SafetyDecision::NeedsApproval {
                            reason,
                            risk,
                            editable_command: None,
                        }
                    }
                    SafetyMode::Auto => match containment {
                        PathContainment::InWorkspaceSafe => {
                            if config.auto_workspace_writes {
                                SafetyDecision::AutoApprove
                            } else {
                                SafetyDecision::NeedsApproval {
                                    reason: format!(
                                        "Workspace writes require approval (auto_workspace_writes=false): '{}'",
                                        path.display()
                                    ),
                                    risk: RiskTier::Mutating,
                                    editable_command: None,
                                }
                            }
                        }
                        PathContainment::InWorkspaceSensitive { reason }
                        | PathContainment::OutsideWorkspace { reason } => {
                            SafetyDecision::NeedsApproval {
                                reason,
                                risk: RiskTier::Escalate,
                                editable_command: None,
                            }
                        }
                    },
                    SafetyMode::Turbo => {
                        Self::check_turbo_breakers(action, breaker, loop_detector)
                    }
                }
            }

            ToolAction::ReadFile { path } => match mode {
                SafetyMode::Review => SafetyDecision::NeedsApproval {
                    reason: format!("Review mode requires approval to read '{}'", path.display()),
                    risk: RiskTier::ReadOnly,
                    editable_command: None,
                },
                SafetyMode::Auto => SafetyDecision::AutoApprove,
                SafetyMode::Turbo => Self::check_turbo_breakers(action, breaker, loop_detector),
            },

            ToolAction::ListDir { path } => match mode {
                SafetyMode::Review => SafetyDecision::NeedsApproval {
                    reason: format!("Review mode requires approval to list '{}'", path.display()),
                    risk: RiskTier::ReadOnly,
                    editable_command: None,
                },
                SafetyMode::Auto => SafetyDecision::AutoApprove,
                SafetyMode::Turbo => Self::check_turbo_breakers(action, breaker, loop_detector),
            },

            ToolAction::SearchKnowledge { query } => match mode {
                SafetyMode::Review => SafetyDecision::NeedsApproval {
                    reason: format!("Review mode requires approval to search knowledge '{query}'"),
                    risk: RiskTier::ReadOnly,
                    editable_command: None,
                },
                SafetyMode::Auto => SafetyDecision::AutoApprove,
                SafetyMode::Turbo => Self::check_turbo_breakers(action, breaker, loop_detector),
            },

            ToolAction::ManageJob {
                action: job_action,
                job_id,
                read_only,
            } => match mode {
                SafetyMode::Review => SafetyDecision::NeedsApproval {
                    reason: format!(
                        "Review mode requires approval for manage_job '{job_action}' ({})",
                        job_id.as_deref().unwrap_or("-")
                    ),
                    risk: if *read_only {
                        RiskTier::ReadOnly
                    } else {
                        RiskTier::Mutating
                    },
                    editable_command: None,
                },
                SafetyMode::Auto => SafetyDecision::AutoApprove,
                SafetyMode::Turbo => {
                    if *read_only {
                        // Polling a running background job via wait/status/tail should count toward
                        // the Turbo step breaker without triggering the 3-repeat LoopDetector.
                        if let Err(step_reason) = breaker.try_step() {
                            SafetyDecision::BreakCircuit {
                                reason: step_reason,
                            }
                        } else {
                            SafetyDecision::AutoApprove
                        }
                    } else {
                        Self::check_turbo_breakers(action, breaker, loop_detector)
                    }
                }
            },
        }
    }

    fn check_turbo_breakers(
        action: &ToolAction,
        breaker: &mut CircuitBreaker,
        loop_detector: &mut LoopDetector,
    ) -> SafetyDecision {
        if let Some(loop_reason) = loop_detector.record_and_check(action) {
            return SafetyDecision::BreakCircuit {
                reason: loop_reason,
            };
        }
        if let Err(step_reason) = breaker.try_step() {
            return SafetyDecision::BreakCircuit {
                reason: step_reason,
            };
        }
        SafetyDecision::AutoApprove
    }
}
