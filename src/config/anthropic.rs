//! Anthropic provider configuration

use serde::{Deserialize, Serialize};

use crate::error::ConfigError;
use crate::types::{MaxTokens, Temperature};

use super::common::{ApiKey, env_parse_opt, env_parse_or_default};

/// Anthropic API configuration
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AnthropicConfig {
    /// API key (required)
    pub api_key: ApiKey,

    /// Model to use
    pub model: AnthropicModel,

    /// Max response tokens
    pub max_tokens: MaxTokens,

    /// Sampling temperature (0.0 - 1.0)
    #[serde(default)]
    pub temperature: Option<Temperature>,

    /// Extended thinking configuration (optional)
    #[serde(default)]
    pub thinking: Option<ThinkingConfig>,
}

/// Extended thinking configuration (matches Claude API)
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ThinkingConfig {
    /// Budget tokens for thinking (minimum 1024, must be < max_tokens)
    budget_tokens: u32,
}

impl ThinkingConfig {
    /// Minimum allowed thinking budget tokens (per Anthropic API requirements).
    pub const MIN_BUDGET: u32 = 1024;

    /// Create a new thinking config with validation
    pub fn new(budget_tokens: u32) -> Result<Self, ConfigError> {
        if budget_tokens < Self::MIN_BUDGET {
            return Err(ConfigError::InvalidValue {
                field: "budget_tokens".to_owned(),
                reason: format!("must be >= {}", Self::MIN_BUDGET),
            });
        }
        Ok(Self { budget_tokens })
    }

    /// Get the thinking budget token count.
    pub fn budget_tokens(&self) -> u32 {
        self.budget_tokens
    }
}

impl AnthropicConfig {
    /// Load configuration from environment variables
    pub fn from_env() -> Result<Self, ConfigError> {
        let api_key = ApiKey::new(std::env::var("ANTHROPIC_API_KEY").map_err(|_| {
            ConfigError::MissingField {
                field: "ANTHROPIC_API_KEY",
            }
        })?)?;

        let model_str = std::env::var("ANTHROPIC_MODEL")
            .unwrap_or_else(|_| AnthropicModel::default().as_str().to_owned());

        let max_tokens = MaxTokens::new(env_parse_or_default::<u32>("ANTHROPIC_MAX_TOKENS")?)
            .unwrap_or_default();

        let temperature: Option<Temperature> = env_parse_opt::<f32>("ANTHROPIC_TEMPERATURE")?
            .map(Temperature::new)
            .transpose()?;

        let thinking: Option<ThinkingConfig> = env_parse_opt::<u32>("ANTHROPIC_THINKING_BUDGET")?
            .map(ThinkingConfig::new)
            .transpose()?;

        Ok(Self {
            api_key,
            model: model_str.parse::<AnthropicModel>()?,
            max_tokens,
            temperature,
            thinking,
        })
    }

    /// Validate the configuration
    pub fn validate(&self) -> Result<(), ConfigError> {
        if let AnthropicModel::Custom(ref s) = self.model {
            if s.is_empty() {
                return Err(ConfigError::InvalidValue {
                    field: "model".to_owned(),
                    reason: "custom model string must not be empty".into(),
                });
            }
        }

        self.model.validate_request_options(
            self.max_tokens,
            self.temperature,
            self.thinking.as_ref(),
        )
    }
}

/// Anthropic model specification
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
#[non_exhaustive]
pub enum AnthropicModel {
    WellKnown(WellKnownAnthropicModel),
    Custom(String),
}

/// Well-known Anthropic models
///
/// The first four are the current models. The dated ones below them have
/// been retired on the Claude API, which answers them with a 404; they are
/// kept so existing code and stored configuration still compile and load.
/// Any other model id works through [`AnthropicModel::Custom`].
#[derive(Debug, Clone, Deserialize, Serialize)]
#[non_exhaustive]
pub enum WellKnownAnthropicModel {
    #[serde(rename = "claude-fable-5-2")]
    ClaudeFable5_2,
    #[serde(rename = "claude-opus-5-5")]
    ClaudeOpus5_5,
    #[serde(rename = "claude-sonnet-5-5")]
    ClaudeSonnet5_5,
    #[serde(rename = "claude-haiku-5-5")]
    ClaudeHaiku5_5,
    /// Retired on the Claude API.
    #[serde(rename = "claude-opus-4-20250514")]
    ClaudeOpus4_20250514,
    /// Retired on the Claude API.
    #[serde(rename = "claude-sonnet-4-20250514")]
    ClaudeSonnet4_20250514,
    /// Retired on the Claude API on 2026-11-30.
    #[serde(rename = "claude-sonnet-4-5-20250929")]
    ClaudeSonnet4_5_20250929,
    /// Retired on the Claude API.
    #[serde(rename = "claude-3-5-haiku-20241022")]
    ClaudeHaiku3_5_20241022,
}

impl AnthropicModel {
    /// Get the model ID string
    pub fn as_str(&self) -> &str {
        match self {
            Self::WellKnown(m) => match m {
                WellKnownAnthropicModel::ClaudeFable5_2 => "claude-fable-5-2",
                WellKnownAnthropicModel::ClaudeOpus5_5 => "claude-opus-5-5",
                WellKnownAnthropicModel::ClaudeSonnet5_5 => "claude-sonnet-5-5",
                WellKnownAnthropicModel::ClaudeHaiku5_5 => "claude-haiku-5-5",
                WellKnownAnthropicModel::ClaudeOpus4_20250514 => "claude-opus-4-20250514",
                WellKnownAnthropicModel::ClaudeSonnet4_20250514 => "claude-sonnet-4-20250514",
                WellKnownAnthropicModel::ClaudeSonnet4_5_20250929 => "claude-sonnet-4-5-20250929",
                WellKnownAnthropicModel::ClaudeHaiku3_5_20241022 => "claude-3-5-haiku-20241022",
            },
            Self::Custom(s) => s,
        }
    }

    /// Check if extended thinking with a token budget is supported.
    ///
    /// This is the `budget_tokens` form that [`ThinkingConfig`] sends. The
    /// current models think adaptively and do not accept a budget, so this
    /// is `false` for them.
    pub fn supports_thinking(&self) -> bool {
        match self {
            Self::WellKnown(m) => match m {
                WellKnownAnthropicModel::ClaudeOpus4_20250514
                | WellKnownAnthropicModel::ClaudeSonnet4_20250514
                | WellKnownAnthropicModel::ClaudeSonnet4_5_20250929 => true,
                WellKnownAnthropicModel::ClaudeFable5_2
                | WellKnownAnthropicModel::ClaudeOpus5_5
                | WellKnownAnthropicModel::ClaudeSonnet5_5
                | WellKnownAnthropicModel::ClaudeHaiku5_5
                | WellKnownAnthropicModel::ClaudeHaiku3_5_20241022 => false,
            },
            Self::Custom(s) => s.contains("claude-opus-4") || s.contains("claude-sonnet-4"),
        }
    }

    /// Whether this known model accepts a custom (non-`1.0`) sampling
    /// temperature under Anthropic API version `2023-06-01`.
    ///
    /// Claude 4.7 and later models deprecate sampling parameters: on
    /// `2023-06-01`, `1.0` is still accepted for backwards compatibility and
    /// any other value returns HTTP 400. Custom model IDs are not
    /// second-guessed.
    pub fn supports_custom_temperature(&self) -> bool {
        match self {
            Self::WellKnown(m) => match m {
                WellKnownAnthropicModel::ClaudeFable5_2
                | WellKnownAnthropicModel::ClaudeOpus5_5
                | WellKnownAnthropicModel::ClaudeSonnet5_5
                | WellKnownAnthropicModel::ClaudeHaiku5_5 => false,
                WellKnownAnthropicModel::ClaudeOpus4_20250514
                | WellKnownAnthropicModel::ClaudeSonnet4_20250514
                | WellKnownAnthropicModel::ClaudeSonnet4_5_20250929
                | WellKnownAnthropicModel::ClaudeHaiku3_5_20241022 => true,
            },
            Self::Custom(_) => true,
        }
    }

    /// Validate a sampling temperature for this model under API version
    /// `2023-06-01`.
    pub fn validate_temperature(
        &self,
        temperature: Temperature,
        thinking_enabled: bool,
    ) -> Result<(), ConfigError> {
        let value = temperature.get();
        if value > 1.0 {
            return Err(ConfigError::InvalidValue {
                field: "temperature".to_owned(),
                reason: format!("Anthropic temperature must be in 0.0..=1.0, got {value}"),
            });
        }
        // `1.0` is an exact IEEE 754 value; compare bit patterns so only the
        // exact API default passes under `2023-06-01`.
        let is_default = value.to_bits() == 1.0_f32.to_bits();
        if !self.supports_custom_temperature() && !is_default {
            return Err(ConfigError::InvalidValue {
                field: "temperature".to_owned(),
                reason: format!(
                    "{} does not accept temperature={value} under API version 2023-06-01; omit temperature (or unset ANTHROPIC_TEMPERATURE)",
                    self.as_str()
                ),
            });
        }
        if thinking_enabled && !is_default {
            return Err(ConfigError::InvalidValue {
                field: "temperature".to_owned(),
                reason: format!(
                    "Anthropic rejects temperature={value} when extended thinking is enabled; omit temperature or use 1.0"
                ),
            });
        }
        Ok(())
    }

    /// Validate an extended thinking budget for this model and token limit.
    pub fn validate_thinking(
        &self,
        thinking: &ThinkingConfig,
        max_tokens: MaxTokens,
    ) -> Result<(), ConfigError> {
        // A custom model is the caller's claim; a known one is checked.
        if matches!(self, Self::WellKnown(_)) && !self.supports_thinking() {
            return Err(ConfigError::InvalidValue {
                field: "thinking".to_owned(),
                reason: format!(
                    "{} does not accept a thinking token budget; unset ANTHROPIC_THINKING_BUDGET, use a provider without thinking configured, or choose a model that does",
                    self.as_str()
                ),
            });
        }
        if thinking.budget_tokens() < ThinkingConfig::MIN_BUDGET {
            return Err(ConfigError::InvalidValue {
                field: "thinking.budget_tokens".to_owned(),
                reason: format!("must be >= {}", ThinkingConfig::MIN_BUDGET),
            });
        }
        if thinking.budget_tokens() >= max_tokens.get() {
            return Err(ConfigError::InvalidValue {
                field: "thinking.budget_tokens".to_owned(),
                reason: "must be < max_tokens".into(),
            });
        }
        Ok(())
    }

    /// Validate request-level options (temperature and extended thinking)
    /// against this model and token limit.
    pub fn validate_request_options(
        &self,
        max_tokens: MaxTokens,
        temperature: Option<Temperature>,
        thinking: Option<&ThinkingConfig>,
    ) -> Result<(), ConfigError> {
        if let Some(temperature) = temperature {
            self.validate_temperature(temperature, thinking.is_some())?;
        }
        if let Some(thinking) = thinking {
            self.validate_thinking(thinking, max_tokens)?;
        }
        Ok(())
    }

    /// Context window in tokens, when the model is a known one.
    pub fn context_window(&self) -> Option<u32> {
        match self {
            Self::WellKnown(m) => Some(match m {
                WellKnownAnthropicModel::ClaudeFable5_2
                | WellKnownAnthropicModel::ClaudeOpus5_5
                | WellKnownAnthropicModel::ClaudeSonnet5_5
                | WellKnownAnthropicModel::ClaudeHaiku5_5 => 1_000_000,
                WellKnownAnthropicModel::ClaudeOpus4_20250514
                | WellKnownAnthropicModel::ClaudeSonnet4_20250514
                | WellKnownAnthropicModel::ClaudeSonnet4_5_20250929
                | WellKnownAnthropicModel::ClaudeHaiku3_5_20241022 => 200_000,
            }),
            Self::Custom(_) => None,
        }
    }
}

impl Default for AnthropicModel {
    fn default() -> Self {
        Self::WellKnown(WellKnownAnthropicModel::ClaudeSonnet5_5)
    }
}

impl std::str::FromStr for AnthropicModel {
    type Err = std::convert::Infallible;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(match s {
            "claude-fable-5-2" => Self::WellKnown(WellKnownAnthropicModel::ClaudeFable5_2),
            "claude-opus-5-5" => Self::WellKnown(WellKnownAnthropicModel::ClaudeOpus5_5),
            "claude-sonnet-5-5" => Self::WellKnown(WellKnownAnthropicModel::ClaudeSonnet5_5),
            "claude-haiku-5-5" => Self::WellKnown(WellKnownAnthropicModel::ClaudeHaiku5_5),
            "claude-opus-4-20250514" => {
                Self::WellKnown(WellKnownAnthropicModel::ClaudeOpus4_20250514)
            }
            "claude-sonnet-4-20250514" => {
                Self::WellKnown(WellKnownAnthropicModel::ClaudeSonnet4_20250514)
            }
            "claude-sonnet-4-5-20250929" => {
                Self::WellKnown(WellKnownAnthropicModel::ClaudeSonnet4_5_20250929)
            }
            "claude-3-5-haiku-20241022" => {
                Self::WellKnown(WellKnownAnthropicModel::ClaudeHaiku3_5_20241022)
            }
            other => Self::Custom(other.to_owned()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thinking_config_validation() {
        ThinkingConfig::new(1024).unwrap();
        ThinkingConfig::new(2048).unwrap();
        ThinkingConfig::new(1023).unwrap_err();
        ThinkingConfig::new(0).unwrap_err();
    }

    #[test]
    fn model_as_str() {
        assert_eq!(
            AnthropicModel::WellKnown(WellKnownAnthropicModel::ClaudeSonnet4_5_20250929).as_str(),
            "claude-sonnet-4-5-20250929"
        );
        assert_eq!(
            AnthropicModel::Custom("claude-3-opus".into()).as_str(),
            "claude-3-opus"
        );
    }

    #[test]
    fn default_model_is_a_current_one() {
        assert_eq!(AnthropicModel::default().as_str(), "claude-sonnet-5-5");
    }

    #[test]
    fn current_models_round_trip_and_take_no_thinking_budget() {
        for id in [
            "claude-fable-5-2",
            "claude-opus-5-5",
            "claude-sonnet-5-5",
            "claude-haiku-5-5",
        ] {
            let parsed: AnthropicModel = id.parse().unwrap();
            assert!(matches!(parsed, AnthropicModel::WellKnown(_)), "{id}");
            assert_eq!(parsed.as_str(), id);
            assert!(!parsed.supports_thinking(), "{id}");
            assert_eq!(serde_json::to_value(&parsed).unwrap(), id);
        }
    }

    #[test]
    fn thinking_budget_is_rejected_on_a_known_model_that_takes_none() {
        let config = |model: &str| AnthropicConfig {
            api_key: ApiKey::new("offline-test-key").unwrap(),
            model: model.parse().unwrap(),
            max_tokens: MaxTokens::new(4096).unwrap(),
            temperature: None,
            thinking: Some(ThinkingConfig::new(1024).unwrap()),
        };

        let error = config("claude-sonnet-5-5").validate().unwrap_err();
        assert!(error.to_string().contains("claude-sonnet-5-5"), "{error}");
        config("claude-sonnet-4-5-20250929").validate().unwrap();
        // A custom model is not second-guessed.
        config("my-proxy-model").validate().unwrap();
    }

    #[test]
    fn temperature_validation_enforces_2023_06_01_rules() {
        let config = |model: &str, temp: Option<f32>, thinking: Option<u32>| AnthropicConfig {
            api_key: ApiKey::new("offline-test-key").unwrap(),
            model: model.parse().unwrap(),
            max_tokens: MaxTokens::new(4096).unwrap(),
            temperature: temp.map(|t| Temperature::new(t).unwrap()),
            thinking: thinking.map(|b| ThinkingConfig::new(b).unwrap()),
        };

        // Temperature-free default works on all current models.
        for id in [
            "claude-fable-5-2",
            "claude-opus-5-5",
            "claude-sonnet-5-5",
            "claude-haiku-5-5",
        ] {
            config(id, None, None).validate().unwrap();
            // 1.0 is still accepted under 2023-06-01 for backwards compatibility.
            config(id, Some(1.0), None).validate().unwrap();
            // Non-default temperatures are rejected before sending.
            let err = config(id, Some(0.7), None).validate().unwrap_err();
            assert!(err.to_string().contains(id), "{err}");
            config(id, Some(0.0), None).validate().unwrap_err();
        }

        // Older models accept 0.0..=1.0 without thinking, and reject != 1.0 with thinking.
        config("claude-sonnet-4-5-20250929", Some(0.7), None)
            .validate()
            .unwrap();
        config("claude-sonnet-4-5-20250929", Some(0.7), Some(1024))
            .validate()
            .unwrap_err();
        config("claude-sonnet-4-5-20250929", Some(1.0), Some(1024))
            .validate()
            .unwrap();

        // Values above 1.0 are invalid for Anthropic on every model.
        config("claude-sonnet-4-5-20250929", Some(1.5), None)
            .validate()
            .unwrap_err();
        config("my-proxy-model", Some(1.5), None)
            .validate()
            .unwrap_err();

        // Custom models are not second-guessed within 0.0..=1.0.
        config("my-proxy-model", Some(0.7), None)
            .validate()
            .unwrap();
    }

    #[test]
    fn context_window_follows_the_model() {
        let window = |id: &str| id.parse::<AnthropicModel>().unwrap().context_window();
        assert_eq!(window("claude-sonnet-5-5"), Some(1_000_000));
        assert_eq!(window("claude-sonnet-4-5-20250929"), Some(200_000));
        assert_eq!(window("my-proxy-model"), None);
    }

    #[test]
    fn model_from_str_recognizes_well_known() {
        let parsed: AnthropicModel = "claude-sonnet-4-5-20250929".parse().unwrap();
        assert!(
            matches!(
                parsed,
                AnthropicModel::WellKnown(WellKnownAnthropicModel::ClaudeSonnet4_5_20250929)
            ),
            "well-known env strings should parse to WellKnown variants, got {parsed:?}"
        );

        let parsed: AnthropicModel = "custom-model".parse().unwrap();
        assert!(
            matches!(parsed, AnthropicModel::Custom(s) if s == "custom-model"),
            "unknown strings should fall back to Custom"
        );
    }
}
