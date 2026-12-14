//! Explicit membership of an agent's personal, continuous conversation.
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use zeroclaw_api::channel::{ChannelConversationScope, ChannelMessage};
use zeroclaw_macros::Configurable;

#[derive(Clone, Debug, Serialize, Deserialize, Configurable)]
#[cfg_attr(feature = "schema-export", derive(schemars::JsonSchema))]
#[prefix = "delegate_agent.continuous"]
#[serde(default)]
pub struct ContinuousConfig {
    /// Keep completed exchanges and a rolling summary deck for this agent.
    pub enabled: bool,
    /// Include local interactive CLI turns, including one-shot prompts.
    pub terminal: bool,
    /// Authenticated owner of RPC Chat and dashboard sessions. Empty excludes them.
    pub principal: String,
    /// Channel instance (kind.alias) to immutable direct-message peer ID.
    pub channels: HashMap<String, String>,
    /// Maximum estimated tokens for the combined deck and recent history.
    pub history_tokens: usize,
    /// Share of history reserved for the rolling deck.
    pub summary_share: f64,
    /// Start a card at this fraction of the raw history allowance.
    pub trigger_ratio: f64,
    /// Fraction of the current route budget that pauses the next dispatch.
    pub emergency_ratio: f64,
    pub max_card_tokens: usize,
    pub timeout_secs: u64,
    /// Allow the daemon to compact all remaining unsummarized exchanges once a day.
    pub nightly_full_compaction: bool,
    /// Prefill the next conversation prefix on a loopback llama.cpp server.
    pub warm_cache: bool,
    /// Daemon local time (24-hour HH:MM).
    pub nightly_at: String,
}
impl Default for ContinuousConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            terminal: false,
            principal: String::new(),
            channels: HashMap::new(),
            history_tokens: 16000,
            summary_share: 0.15,
            trigger_ratio: 0.8,
            emergency_ratio: 0.95,
            max_card_tokens: 1000,
            timeout_secs: 60,
            nightly_full_compaction: false,
            warm_cache: false,
            nightly_at: "03:00".into(),
        }
    }
}
impl ContinuousConfig {
    pub fn validate(&self) -> anyhow::Result<()> {
        if !self.enabled {
            return Ok(());
        }
        if self.nightly_full_compaction {
            anyhow::ensure!(
                self.nightly_at.len() == 5
                    && self.nightly_at.as_bytes()[2] == b':'
                    && self
                        .nightly_at
                        .bytes()
                        .enumerate()
                        .all(|(i, c)| i == 2 || c.is_ascii_digit())
                    && chrono::NaiveTime::parse_from_str(&self.nightly_at, "%H:%M").is_ok(),
                "continuous nightly_at must use HH:MM"
            );
        }
        anyhow::ensure!(
            self.terminal || !self.principal.is_empty() || !self.channels.is_empty(),
            "continuous conversation needs an explicit owner binding"
        );
        anyhow::ensure!(
            self.principal.trim() == self.principal
                && self.principal != "*"
                && self.channels.iter().all(|(key, peer)| key
                    .split_once('.')
                    .is_some_and(|(a, b)| !a.is_empty() && !b.is_empty())
                    && !peer.trim().is_empty()
                    && peer.trim() == peer
                    && peer != "*"),
            "continuous conversation requires exact identities"
        );
        anyhow::ensure!(
            (1024..=1_000_000).contains(&self.history_tokens)
                && (0.05..=0.75).contains(&self.summary_share)
                // Reserve 48 tokens for card provenance and at least 64 for its body.
                && self.history_tokens as f64 * self.summary_share >= 112.
                && (0.25..=1.).contains(&self.trigger_ratio)
                && self.trigger_ratio < self.emergency_ratio
                && self.emergency_ratio <= 1.
                && (64..=16384).contains(&self.max_card_tokens)
                && (1..=300).contains(&self.timeout_secs),
            "invalid continuous conversation budget"
        );
        Ok(())
    }

    /// Every admitted connector uses the same existing principal. No channel
    /// name, sender label, transient call ID or RPC session enters this key.
    pub fn owner(&self, agent: &str) -> zeroclaw_api::memory_traits::PrincipalScope {
        let id = if self.principal.is_empty() {
            zeroclaw_api::principal::PrincipalId::SHARED_OPERATOR
        } else {
            &self.principal
        };
        zeroclaw_api::memory_traits::PrincipalScope::new(id).with_agent(Some(agent.to_owned()))
    }

    pub fn memory_session(&self, agent: &str) -> String {
        use sha2::{Digest, Sha256};
        let owner = self.owner(agent);
        let mut digest = Sha256::new();
        digest.update(agent.as_bytes());
        digest.update([0]);
        digest.update(owner.principal_id.as_bytes());
        format!("continuous_{:x}", digest.finalize())
    }

    pub fn owns(&self, principal: Option<&str>) -> bool {
        self.enabled && !self.principal.is_empty() && principal == Some(self.principal.as_str())
    }

    pub fn direct(&self, msg: &ChannelMessage, verified_dm: bool) -> bool {
        if !self.enabled
            || msg.passive_context
            // A live call carries a transport thread for interruption and
            // replies. Its private contact still owns the conversation.
            || (msg.thread_ts.is_some() && !(msg.voice_origin
                && msg.interruption_scope_id.as_deref().is_some_and(|s|!s.is_empty())
                && msg.platform_sender_id.is_some()))
            || msg.conversation_scope != ChannelConversationScope::Sender
        {
            return false;
        }
        let Some(alias) = msg.channel_alias.as_deref() else {
            return false;
        };
        let Some(peer) = self.channels.get(&format!("{}.{}", msg.channel, alias)) else {
            return false;
        };
        if peer.is_empty() || peer == "*" || peer != &msg.reply_target {
            return false;
        }
        // Some transports address the bot's DM by a private room ID. Only
        // accept that ID when the adapter positively identifies a DM.
        match msg.platform_sender_id.as_deref() {
            Some(id) => id == peer,
            None => verified_dm,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn continuous_requires_explicit_private_identity() {
        let mut p = ContinuousConfig::default();
        let mut msg = ChannelMessage {
            channel: "telegram".into(),
            channel_alias: Some("bot".into()),
            sender: "unsafe display name".into(),
            platform_sender_id: Some("17".into()),
            reply_target: "17".into(),
            ..Default::default()
        };
        p.channels.insert("telegram.bot".into(), "17".into());
        assert!(!p.direct(&msg, true));
        p.enabled = true;
        assert!(p.direct(&msg, false));
        assert!(!p.owns(None));
        assert!(!p.owns(Some("")));
        msg.platform_sender_id = Some("18".into());
        assert!(!p.direct(&msg, true));
        msg.platform_sender_id = None;
        assert!(!p.direct(&msg, false));
        assert!(p.direct(&msg, true));
        msg.passive_context = true;
        assert!(!p.direct(&msg, true));
        msg.passive_context = false;
        msg.conversation_scope = ChannelConversationScope::ReplyTarget;
        assert!(!p.direct(&msg, true));
    }
    #[test]
    fn continuous_rejects_wildcards_and_unbounded_budgets() {
        let mut p = ContinuousConfig {
            enabled: true,
            ..Default::default()
        };
        assert!(p.validate().is_err());
        p.terminal = true;
        assert!(p.validate().is_ok());
        p.history_tokens = 1024;
        p.summary_share = 0.05;
        assert!(p.validate().is_err());
        p.summary_share = 0.15;
        assert!(p.validate().is_ok());
        p.principal = "*".into();
        assert!(p.validate().is_err());
        p.principal = "user:owner".into();
        p.emergency_ratio = p.trigger_ratio;
        assert!(p.validate().is_err());
        p.emergency_ratio = 0.95;
        p.trigger_ratio = f64::NAN;
        assert!(p.validate().is_err());
    }

    #[test]
    fn continuous_agent_config_roundtrips_and_defaults_to_isolation() {
        let agent: crate::schema::AliasedAgentConfig = toml::from_str(
            r#"
[continuous]
enabled = true
terminal = true
principal = "user:fixture"
[continuous.channels]
"telegram.bot" = "42"
"simplex.phone" = "17"
"#,
        )
        .unwrap();
        let restored: crate::schema::AliasedAgentConfig =
            toml::from_str(&toml::to_string(&agent).unwrap()).unwrap();
        assert!(restored.continuous.owns(Some("user:fixture")));
        assert_eq!(restored.continuous.channels["simplex.phone"], "17");
        assert!(
            !crate::schema::AliasedAgentConfig::default()
                .continuous
                .enabled
        );
    }
}
