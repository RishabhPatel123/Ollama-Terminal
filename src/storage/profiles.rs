use std::str::FromStr;

use anyhow::Context;
use rusqlite::{params, OptionalExtension, Row};

use crate::config::DEFAULT_BASE_URL;
use crate::storage::models::{NewProfile, Profile, SafetyMode};
use crate::storage::{new_uuid, now_epoch_ms, Database};

impl Database {
    /// Create a new connection profile.
    pub fn create_profile(&self, input: NewProfile) -> anyhow::Result<Profile> {
        let id = new_uuid();
        let now = now_epoch_ms();
        let custom_headers_json = if input.custom_headers_json.trim().is_empty() {
            "{}".to_string()
        } else {
            input.custom_headers_json
        };
        let ollama_options_json = if input.ollama_options_json.trim().is_empty() {
            "{}".to_string()
        } else {
            input.ollama_options_json
        };
        let device_slices_json = if input.device_slices_json.trim().is_empty() {
            "{}".to_string()
        } else {
            input.device_slices_json
        };

        self.with_conn(|conn| {
            conn.execute(
                "INSERT INTO profiles (
                    id, name, base_url, auth_bearer_token, custom_headers_json,
                    default_model, safety_mode, system_prompt, ollama_options_json,
                    device_slices_json, created_at, updated_at
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
                params![
                    id,
                    input.name,
                    input.base_url,
                    input.auth_bearer_token,
                    custom_headers_json,
                    input.default_model,
                    input.safety_mode.as_str(),
                    input.system_prompt,
                    ollama_options_json,
                    device_slices_json,
                    now,
                    now,
                ],
            )
            .context("failed to insert profile")?;

            Ok(Profile {
                id,
                name: input.name,
                base_url: input.base_url,
                auth_bearer_token: input.auth_bearer_token,
                custom_headers_json,
                default_model: input.default_model,
                safety_mode: input.safety_mode,
                system_prompt: input.system_prompt,
                ollama_options_json,
                device_slices_json,
                created_at: now,
                updated_at: now,
            })
        })
    }

    /// Fetch a profile by ID.
    pub fn get_profile(&self, id: &str) -> anyhow::Result<Option<Profile>> {
        self.with_conn(|conn| {
            conn.query_row(
                "SELECT id, name, base_url, auth_bearer_token, custom_headers_json,
                        default_model, safety_mode, system_prompt, ollama_options_json,
                        device_slices_json, created_at, updated_at
                 FROM profiles WHERE id = ?1",
                params![id],
                row_to_profile,
            )
            .optional()
            .context("failed to fetch profile")
        })
    }

    /// Fetch a profile by unique name.
    pub fn get_profile_by_name(&self, name: &str) -> anyhow::Result<Option<Profile>> {
        self.with_conn(|conn| {
            conn.query_row(
                "SELECT id, name, base_url, auth_bearer_token, custom_headers_json,
                        default_model, safety_mode, system_prompt, ollama_options_json,
                        device_slices_json, created_at, updated_at
                 FROM profiles WHERE name = ?1",
                params![name],
                row_to_profile,
            )
            .optional()
            .context("failed to fetch profile by name")
        })
    }

    /// List all profiles ordered by creation timestamp ascending.
    pub fn list_profiles(&self) -> anyhow::Result<Vec<Profile>> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, name, base_url, auth_bearer_token, custom_headers_json,
                        default_model, safety_mode, system_prompt, ollama_options_json,
                        device_slices_json, created_at, updated_at
                 FROM profiles
                 ORDER BY created_at ASC, name ASC",
            )?;
            let rows = stmt
                .query_map([], row_to_profile)?
                .collect::<Result<Vec<_>, _>>()?;
            Ok(rows)
        })
    }

    /// Update an existing profile, refreshing `updated_at`.
    pub fn update_profile(&self, profile: &Profile) -> anyhow::Result<Profile> {
        let updated_at = now_epoch_ms();
        self.with_conn(|conn| {
            let affected = conn.execute(
                "UPDATE profiles SET
                    name = ?2,
                    base_url = ?3,
                    auth_bearer_token = ?4,
                    custom_headers_json = ?5,
                    default_model = ?6,
                    safety_mode = ?7,
                    system_prompt = ?8,
                    ollama_options_json = ?9,
                    device_slices_json = ?10,
                    updated_at = ?11
                 WHERE id = ?1",
                params![
                    profile.id,
                    profile.name,
                    profile.base_url,
                    profile.auth_bearer_token,
                    profile.custom_headers_json,
                    profile.default_model,
                    profile.safety_mode.as_str(),
                    profile.system_prompt,
                    profile.ollama_options_json,
                    profile.device_slices_json,
                    updated_at,
                ],
            )?;
            if affected == 0 {
                anyhow::bail!("profile not found: {}", profile.id);
            }
            let mut updated = profile.clone();
            updated.updated_at = updated_at;
            Ok(updated)
        })
    }

    /// Delete a profile by ID (cascades to threads, messages, and profile-scoped knowledge).
    pub fn delete_profile(&self, id: &str) -> anyhow::Result<bool> {
        self.with_conn(|conn| {
            let affected = conn.execute("DELETE FROM profiles WHERE id = ?1", params![id])?;
            Ok(affected > 0)
        })
    }

    /// Bootstrap a default profile if no profiles exist yet, otherwise return the first profile.
    pub fn ensure_default_profile(&self) -> anyhow::Result<Profile> {
        if let Some(existing) = self.list_profiles()?.into_iter().next() {
            return Ok(existing);
        }

        self.create_profile(NewProfile {
            name: "Default".to_string(),
            base_url: DEFAULT_BASE_URL.to_string(),
            auth_bearer_token: None,
            custom_headers_json: "{}".to_string(),
            default_model: String::new(),
            safety_mode: SafetyMode::Review,
            system_prompt: String::new(),
            ollama_options_json: "{}".to_string(),
            device_slices_json: "{}".to_string(),
        })
    }

    /// Async wrapper for `ensure_default_profile`.
    pub async fn ensure_default_profile_async(&self) -> anyhow::Result<Profile> {
        let db = self.clone();
        tokio::task::spawn_blocking(move || db.ensure_default_profile())
            .await
            .context("ensure_default_profile task failed")?
    }
}

fn row_to_profile(row: &Row<'_>) -> rusqlite::Result<Profile> {
    let safety_str: String = row.get(6)?;
    let safety_mode = SafetyMode::from_str(&safety_str).map_err(|e| {
        rusqlite::Error::FromSqlConversionFailure(
            6,
            rusqlite::types::Type::Text,
            e.into(),
        )
    })?;

    Ok(Profile {
        id: row.get(0)?,
        name: row.get(1)?,
        base_url: row.get(2)?,
        auth_bearer_token: row.get(3)?,
        custom_headers_json: row.get(4)?,
        default_model: row.get(5)?,
        safety_mode,
        system_prompt: row.get(7)?,
        ollama_options_json: row.get(8)?,
        device_slices_json: row.get(9)?,
        created_at: row.get(10)?,
        updated_at: row.get(11)?,
    })
}
