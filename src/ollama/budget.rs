use crate::config::{DEFAULT_NUM_CTX, MAX_NUM_CTX_CAP, MIN_NUM_CTX};
use crate::ollama::types::ShowResponse;
use crate::storage::knowledge::estimate_tokens;

/// Standard GUI context-window presets.
pub const NUM_CTX_PRESETS: [u32; 3] = [8_192, 16_384, 32_768];

/// Utilization threshold (percentage) enabling the manual Compact option in UI (`>= 50%`).
pub const BUDGET_COMPACT_MANUAL_PERCENT: u64 = 50;
/// Utilization threshold (percentage) triggering automatic AI compaction (`>= 90%`).
pub const BUDGET_COMPACT_AUTO_PERCENT: u64 = 90;
/// Utilization threshold (percentage) triggering high-usage warning (`>= 80%`).
pub const BUDGET_WARN_PERCENT: u64 = 80;
/// Utilization threshold (percentage) triggering critical-usage highlight (`>= 95%`).
pub const BUDGET_CRITICAL_PERCENT: u64 = 95;

/// Input token breakdown used to compute the live context-budget gauge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextBudgetInput {
    pub base_system_tokens: u32,
    pub device_context_tokens: u32,
    pub always_on_rules_tokens: u32,
    pub attached_knowledge_tokens: u32,
    pub tool_schema_tokens: u32,
    pub conversation_history_tokens: u32,
    pub effective_num_ctx: u32,
    pub serving_context_length: Option<u32>,
}

impl Default for ContextBudgetInput {
    fn default() -> Self {
        Self {
            base_system_tokens: 0,
            device_context_tokens: 0,
            always_on_rules_tokens: 0,
            attached_knowledge_tokens: 0,
            tool_schema_tokens: 0,
            conversation_history_tokens: 0,
            effective_num_ctx: DEFAULT_NUM_CTX,
            serving_context_length: None,
        }
    }
}

impl ContextBudgetInput {
    /// Compute the live [`ContextBudgetReport`].
    pub fn evaluate(&self) -> ContextBudgetReport {
        ContextBudgetReport::from_input(*self)
    }
}

/// Live context-budget breakdown and utilization warnings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContextBudgetReport {
    pub base_system_tokens: u32,
    pub device_context_tokens: u32,
    pub always_on_rules_tokens: u32,
    pub attached_knowledge_tokens: u32,
    pub tool_schema_tokens: u32,
    pub conversation_history_tokens: u32,
    pub total_tokens: u32,
    pub effective_num_ctx: u32,
    pub serving_context_length: Option<u32>,
    pub utilization: f32,
    pub remaining_tokens: i64,
    pub warn_high: bool,
    pub critical: bool,
    pub compact_available: bool,
    pub auto_compact_needed: bool,
    pub exceeds_serving_limit: bool,
}

impl ContextBudgetReport {
    /// Compute a [`ContextBudgetReport`] from component token counts and active `num_ctx`.
    pub fn from_input(input: ContextBudgetInput) -> Self {
        let total_tokens = input
            .base_system_tokens
            .saturating_add(input.device_context_tokens)
            .saturating_add(input.always_on_rules_tokens)
            .saturating_add(input.attached_knowledge_tokens)
            .saturating_add(input.tool_schema_tokens)
            .saturating_add(input.conversation_history_tokens);

        let effective = input.effective_num_ctx;
        let utilization = if effective == 0 {
            if total_tokens == 0 {
                0.0
            } else {
                1.0
            }
        } else {
            total_tokens as f32 / effective as f32
        };

        let remaining_tokens = effective as i64 - total_tokens as i64;

        let (warn_high, critical, compact_available, auto_compact_needed) = if effective == 0 {
            let nz = total_tokens > 0;
            (nz, nz, nz, nz)
        } else {
            let lhs = u64::from(total_tokens).saturating_mul(100);
            let rhs_warn = u64::from(effective).saturating_mul(BUDGET_WARN_PERCENT);
            let rhs_crit = u64::from(effective).saturating_mul(BUDGET_CRITICAL_PERCENT);
            let rhs_manual = u64::from(effective).saturating_mul(BUDGET_COMPACT_MANUAL_PERCENT);
            let rhs_auto = u64::from(effective).saturating_mul(BUDGET_COMPACT_AUTO_PERCENT);
            (
                lhs >= rhs_warn,
                lhs >= rhs_crit,
                lhs >= rhs_manual,
                lhs >= rhs_auto,
            )
        };

        let exceeds_serving_limit = matches!(
            input.serving_context_length,
            Some(serving_limit) if effective > serving_limit
        );

        Self {
            base_system_tokens: input.base_system_tokens,
            device_context_tokens: input.device_context_tokens,
            always_on_rules_tokens: input.always_on_rules_tokens,
            attached_knowledge_tokens: input.attached_knowledge_tokens,
            tool_schema_tokens: input.tool_schema_tokens,
            conversation_history_tokens: input.conversation_history_tokens,
            total_tokens,
            effective_num_ctx: effective,
            serving_context_length: input.serving_context_length,
            utilization,
            remaining_tokens,
            warn_high,
            critical,
            compact_available,
            auto_compact_needed,
            exceeds_serving_limit,
        }
    }
}

/// Deterministic token estimate helper returning `u32` for context budgeting.
pub fn estimate_text_tokens(text: &str) -> u32 {
    if text.is_empty() {
        return 0;
    }
    u32::try_from(estimate_tokens(text).max(0)).unwrap_or(u32::MAX)
}

/// Clamp user-supplied `num_ctx` to `[1024, max(serving_context_length, 262144)]`.
pub fn clamp_num_ctx(requested: u32, show: Option<&ShowResponse>) -> u32 {
    let serving = show.and_then(|s| s.serving_context_length);
    let upper = serving.unwrap_or(MAX_NUM_CTX_CAP).max(MAX_NUM_CTX_CAP);
    requested.clamp(MIN_NUM_CTX, upper)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_num_ctx_respects_bounds() {
        assert_eq!(clamp_num_ctx(512, None), MIN_NUM_CTX);
        assert_eq!(clamp_num_ctx(16_384, None), 16_384);
        assert_eq!(clamp_num_ctx(500_000, None), MAX_NUM_CTX_CAP);
    }

    #[test]
    fn empty_text_estimates_zero_tokens() {
        assert_eq!(estimate_text_tokens(""), 0);
        assert!(estimate_text_tokens("hello") > 0);
    }

    #[test]
    fn compaction_thresholds_trigger_at_50_and_90_percent() {
        let low = ContextBudgetInput {
            conversation_history_tokens: 499,
            effective_num_ctx: 1_000,
            ..Default::default()
        }
        .evaluate();
        assert!(!low.compact_available);
        assert!(!low.auto_compact_needed);

        let mid = ContextBudgetInput {
            conversation_history_tokens: 500,
            effective_num_ctx: 1_000,
            ..Default::default()
        }
        .evaluate();
        assert!(mid.compact_available);
        assert!(!mid.auto_compact_needed);

        let high = ContextBudgetInput {
            conversation_history_tokens: 900,
            effective_num_ctx: 1_000,
            ..Default::default()
        }
        .evaluate();
        assert!(high.compact_available);
        assert!(high.auto_compact_needed);
        assert!(high.warn_high);
    }
}
