use once_cell::sync::Lazy;
use regex::{Captures, Regex};

/// Replacement markers emitted by the secret scrubber.
pub const REDACTED_MARKER: &str = "[REDACTED]";
pub const REDACTED_SECRET_MARKER: &str = "[REDACTED_SECRET]";
pub const REDACTED_PRIVATE_KEY_MARKER: &str = "[REDACTED_PRIVATE_KEY]";

static PEM_PRIVATE_KEY_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    )
    .expect("valid PEM private key regex")
});

static AUTH_HEADER_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r#"(?i)(Authorization\s*:\s*(?:Bearer|Basic|Token)\s+)(?:\\"((?:[^\\"\r\n]|\\[^"\r\n])+)\\"|\\'((?:[^\\'\r\n]|\\[^'\r\n])+)\\'|"([^"\r\n]+)"|'([^'\r\n]+)'|((?:[^\s"'\r\n\\]|\\[^"'\r\n])+))"#,
    )
    .expect("valid Authorization header regex")
});

static BEARER_TOKEN_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r#"(?i)(Bearer\s+)(?:\\"((?:[^\\"\r\n]|\\[^"\r\n])+)\\"|\\'((?:[^\\'\r\n]|\\[^'\r\n])+)\\'|"([^"\r\n]+)"|'([^'\r\n]+)'|([A-Za-z0-9\-._~+/]+=*))"#,
    )
    .expect("valid Bearer token regex")
});

static URL_CREDS_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?i)(https?://[^/\s:@]+:)[^@\s/]+(@)").expect("valid URL creds regex")
});

static PROVIDER_TOKENS_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"(?x)
        \b(?:
            gh[pousr]_[A-Za-z0-9_]{20,}
            | github_pat_[A-Za-z0-9_]{20,}
            | AKIA[0-9A-Z]{16}
            | sk-[A-Za-z0-9\-_]{20,}
            | hf_[A-Za-z0-9]{20,}
            | xox[baprs]-[A-Za-z0-9-]{10,}
            | eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}
        )\b
        ",
    )
    .expect("valid provider token regex")
});

static SENSITIVE_KV_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r#"(?i)\b([A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|PWD|CREDENTIAL|AUTH|APIKEY|PRIVATE_KEY)[A-Z0-9_]*)(\\"|\\'|["']?)\s*([=:])\s*(?:\\"((?:[^\\"\r\n]|\\[^"\r\n])+)\\"|\\'((?:[^\\'\r\n]|\\[^'\r\n])+)\\'|"((?:\\.|[^"\\\r\n])+)"|'((?:\\.|[^'\\\r\n])+)'|((?:[^\s\r\n;"'\\]|\\[^"'\r\n])+))"#,
    )
    .expect("valid sensitive key-value regex")
});

/// Scrub static secret patterns from `input`.
pub fn scrub(input: &str) -> String {
    scrub_with_secrets(input, &[])
}

/// Scrub dynamic profile secrets and static secret patterns from `input`.
///
/// Order of operations (SPEC §5.2):
/// 1. Dynamic profile secrets (non-empty strings, longest-first single pass) -> `[REDACTED_SECRET]`
/// 2. PEM private keys -> `[REDACTED_PRIVATE_KEY]`
/// 3. HTTP `Authorization` headers and `Bearer` tokens -> `[REDACTED]`
/// 4. URL embedded credentials -> `scheme://user:[REDACTED]@host`
/// 5. Known provider tokens (GitHub, AWS, OpenAI/Anthropic, HuggingFace, Slack, JWT) -> `[REDACTED]`
/// 6. Sensitive `KEY`/`TOKEN`/`SECRET`/`PASSWORD`/etc. key-value assignments -> `KEY=[REDACTED]`
pub fn scrub_with_secrets(input: &str, dynamic_secrets: &[&str]) -> String {
    if input.is_empty() {
        return String::new();
    }

    let mut out = scrub_dynamic_secrets(input, dynamic_secrets);

    out = PEM_PRIVATE_KEY_RE
        .replace_all(&out, REDACTED_PRIVATE_KEY_MARKER)
        .into_owned();

    out = AUTH_HEADER_RE
        .replace_all(&out, |caps: &Captures<'_>| {
            let val = caps
                .get(2)
                .or_else(|| caps.get(3))
                .or_else(|| caps.get(4))
                .or_else(|| caps.get(5))
                .or_else(|| caps.get(6))
                .map(|m| m.as_str())
                .unwrap_or("");
            if is_already_redacted(val) {
                caps[0].to_string()
            } else {
                format!("{}{}", &caps[1], REDACTED_MARKER)
            }
        })
        .into_owned();

    out = BEARER_TOKEN_RE
        .replace_all(&out, |caps: &Captures<'_>| {
            let val = caps
                .get(2)
                .or_else(|| caps.get(3))
                .or_else(|| caps.get(4))
                .or_else(|| caps.get(5))
                .or_else(|| caps.get(6))
                .map(|m| m.as_str())
                .unwrap_or("");
            if is_already_redacted(val) {
                caps[0].to_string()
            } else {
                format!("{}{}", &caps[1], REDACTED_MARKER)
            }
        })
        .into_owned();

    out = URL_CREDS_RE
        .replace_all(&out, |caps: &Captures<'_>| {
            format!("{}{}{}", &caps[1], REDACTED_MARKER, &caps[2])
        })
        .into_owned();

    out = PROVIDER_TOKENS_RE
        .replace_all(&out, REDACTED_MARKER)
        .into_owned();

    out = SENSITIVE_KV_RE
        .replace_all(&out, |caps: &Captures<'_>| {
            let key = &caps[1];
            let key_quote = &caps[2];
            let sep = &caps[3];
            let edq_val = caps.get(4).map(|m| m.as_str());
            let esq_val = caps.get(5).map(|m| m.as_str());
            let dq_val = caps.get(6).map(|m| m.as_str());
            let sq_val = caps.get(7).map(|m| m.as_str());
            let uq_val = caps.get(8).map(|m| m.as_str());
            let raw_val = edq_val
                .or(esq_val)
                .or(dq_val)
                .or(sq_val)
                .or(uq_val)
                .unwrap_or("");

            // Preserve already-redacted values or Authorization scheme keywords handled above.
            if is_already_redacted(raw_val)
                || (key.eq_ignore_ascii_case("authorization")
                    && (raw_val.eq_ignore_ascii_case("bearer")
                        || raw_val.eq_ignore_ascii_case("basic")
                        || raw_val.eq_ignore_ascii_case("token")))
            {
                return caps[0].to_string();
            }

            // Preserve valid JSON syntax (including escaped JSON) when scrubbing quoted pairs.
            if key_quote == "\"" && dq_val.is_some() {
                format!("{key}{key_quote}{sep}\"{REDACTED_MARKER}\"")
            } else if key_quote == "'" && sq_val.is_some() {
                format!("{key}{key_quote}{sep}'{REDACTED_MARKER}'")
            } else if key_quote == "\\\"" && edq_val.is_some() {
                format!("{key}{key_quote}{sep}\\\"{REDACTED_MARKER}\\\"")
            } else if key_quote == "\\'" && esq_val.is_some() {
                format!("{key}{key_quote}{sep}\\'{REDACTED_MARKER}\\'")
            } else {
                format!("{key}{key_quote}{sep}{REDACTED_MARKER}")
            }
        })
        .into_owned();

    out
}

fn is_already_redacted(val: &str) -> bool {
    val == REDACTED_MARKER
        || val == REDACTED_SECRET_MARKER
        || val == REDACTED_PRIVATE_KEY_MARKER
}

fn scrub_dynamic_secrets(input: &str, dynamic_secrets: &[&str]) -> String {
    let mut secrets: Vec<&str> = dynamic_secrets
        .iter()
        .copied()
        .filter(|s| {
            !s.is_empty()
                && *s != REDACTED_MARKER
                && *s != REDACTED_SECRET_MARKER
                && *s != REDACTED_PRIVATE_KEY_MARKER
        })
        .collect();

    if secrets.is_empty() {
        return input.to_string();
    }

    // Longest-first avoids partial-prefix matches shadowing longer secrets.
    secrets.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    secrets.dedup();

    let pattern = secrets
        .iter()
        .map(|s| regex::escape(s))
        .collect::<Vec<_>>()
        .join("|");

    match Regex::new(&pattern) {
        Ok(re) => re.replace_all(input, REDACTED_SECRET_MARKER).into_owned(),
        Err(_) => {
            // Fallback sequential replacement if combined regex ever exceeded limits.
            let mut cur = input.to_string();
            for secret in secrets {
                cur = cur.replace(secret, REDACTED_SECRET_MARKER);
            }
            cur
        }
    }
}

/// Convenience helper for optional strings.
pub fn scrub_opt_with_secrets(input: Option<&str>, dynamic_secrets: &[&str]) -> Option<String> {
    input.map(|s| scrub_with_secrets(s, dynamic_secrets))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scrubs_dynamic_and_static_secrets() {
        let raw = "Header Authorization: Bearer my-super-secret-123\n\
                   URL https://alice:s3cr3tPass@example.com/api\n\
                   GH=ghp_1234567890abcdef1234567890abcdef1234\n\
                   PAT=github_pat_1234567890abcdef1234567890abcdef1234\n\
                   AWS=AKIAIOSFODNN7EXAMPLE\n\
                   OAI=sk-proj1234567890abcdefghij1234\n\
                   HF=hf_abcdefghijklmnopqrstuvwxyz12\n\
                   SLK=xoxb-1234567890-1234567890-abcdef\n\
                   JWT=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U\n\
                   DB_PASSWORD=\"p@ss w0rd!\"\n\
                   CUSTOM_KEY=xyz999\n\
                   -----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA...\n-----END RSA PRIVATE KEY-----";

        let scrubbed = scrub_with_secrets(raw, &["my-super-secret-123", "xyz999", ""]);
        assert!(!scrubbed.contains("my-super-secret-123"));
        assert!(!scrubbed.contains("s3cr3tPass"));
        assert!(!scrubbed.contains("ghp_123456"));
        assert!(!scrubbed.contains("github_pat_123456"));
        assert!(!scrubbed.contains("AKIAIOSFODNN7EXAMPLE"));
        assert!(!scrubbed.contains("sk-proj123456"));
        assert!(!scrubbed.contains("hf_abcdef"));
        assert!(!scrubbed.contains("xoxb-123456"));
        assert!(!scrubbed.contains("eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"));
        assert!(!scrubbed.contains("p@ss w0rd!"));
        assert!(!scrubbed.contains("xyz999"));
        assert!(!scrubbed.contains("MIIEowIBAAKCAQEA"));

        assert!(scrubbed.contains("Authorization: Bearer [REDACTED_SECRET]"));
        assert!(scrubbed.contains("https://alice:[REDACTED]@example.com/api"));
        assert!(scrubbed.contains("DB_PASSWORD=[REDACTED]"));
        assert!(scrubbed.contains(REDACTED_PRIVATE_KEY_MARKER));
    }

    #[test]
    fn preserves_authorization_bearer_marker_without_mangling() {
        let raw = "Authorization: Bearer rawtoken123456";
        let scrubbed = scrub(raw);
        assert_eq!(scrubbed, "Authorization: Bearer [REDACTED]");
    }

    #[test]
    fn preserves_valid_json_when_scrubbing_tool_calls() {
        let json = r#"[{"function":{"name":"run_command","arguments":{"command":"echo API_KEY=supersecret123","auth_token":"tok_abc"}}}]"#;
        let scrubbed = scrub(json);
        assert!(!scrubbed.contains("supersecret123"));
        assert!(!scrubbed.contains("tok_abc"));
        let parsed: serde_json::Value =
            serde_json::from_str(&scrubbed).expect("scrubbed JSON remains valid");
        assert_eq!(
            parsed[0]["function"]["arguments"]["command"],
            "echo API_KEY=[REDACTED]"
        );
        assert_eq!(
            parsed[0]["function"]["arguments"]["auth_token"],
            "[REDACTED]"
        );
    }

    #[test]
    fn scrubs_escaped_quotes_uppercase_urls_and_quoted_auth_schemes() {
        let escaped_json = r#"[{"function":{"name":"run_command","arguments":{"command":"echo API_KEY=\"supersecret123\" TOKEN=\'single_sec_456\'"}}}]"#;
        let scrubbed_ej = scrub(escaped_json);
        assert!(!scrubbed_ej.contains("supersecret123"));
        assert!(!scrubbed_ej.contains("single_sec_456"));
        let parsed: serde_json::Value =
            serde_json::from_str(&scrubbed_ej).expect("escaped JSON remains valid after scrubbing");
        assert_eq!(
            parsed[0]["function"]["arguments"]["command"],
            "echo API_KEY=[REDACTED] TOKEN=[REDACTED]"
        );

        let upper_url = "HTTPS://deploy_user:SuperSecretPass99@git.example.com/org/repo.git";
        assert_eq!(
            scrub(upper_url),
            "HTTPS://deploy_user:[REDACTED]@git.example.com/org/repo.git"
        );

        assert_eq!(
            scrub(r#"Authorization: Bearer "my_quoted_bearer_secret_123""#),
            "Authorization: Bearer [REDACTED]"
        );
        assert_eq!(
            scrub(r#"Authorization: Basic 'dXNlcjpwYXNz'"#),
            "Authorization: Basic [REDACTED]"
        );
        assert_eq!(
            scrub(r#"Authorization: Token \"quoted_tok_789\""#),
            "Authorization: Token [REDACTED]"
        );
        assert_eq!(
            scrub(r#"Bearer "standalone_quoted_secret""#),
            "Bearer [REDACTED]"
        );
    }
}
