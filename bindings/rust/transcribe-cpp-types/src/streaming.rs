//! Streaming data types: the owned option/result types a
//! `transcribe_cpp::Stream` exchanges.

use crate::family::StreamExtension;
use crate::types::CommitPolicy;

/// Options for beginning a stream.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(default)
)]
pub struct StreamOptions {
    /// When committed text grows. Default [`CommitPolicy::Auto`].
    pub commit_policy: CommitPolicy,
    /// Consecutive agreeing hypotheses required before a prefix commits
    /// (stable-prefix policies). 0 selects the library default (3).
    pub stable_prefix_agreement_n: u32,
    /// Optional family-specific stream extension.
    pub family: Option<StreamExtension>,
    /// Run the engine's Earshot VAD on every fed frame (the `vad_*` /
    /// `audio_level_dbfs` telemetry on [`StreamUpdate`]) and skip feed slices
    /// that are silence while the model holds no audio. Default true.
    pub enable_vad: bool,
    /// VAD threshold in [0.05, 0.95]; out of range takes the default 0.50.
    pub vad_threshold: f32,
    /// Reserved, no effect. Default 450.
    pub vad_prefill_ms: u32,
    /// How long the VAD stays in speech after the last voiced frame, in ms.
    /// Default 1200.
    pub vad_hangover_ms: u32,
}

impl Default for StreamOptions {
    fn default() -> Self {
        Self {
            commit_policy: CommitPolicy::Auto,
            stable_prefix_agreement_n: 0,
            family: None,
            enable_vad: true,
            vad_threshold: 0.50,
            vad_prefill_ms: 450,
            vad_hangover_ms: 1200,
        }
    }
}

/// Per-call change metadata from `feed`/`finalize`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(default)
)]
pub struct StreamUpdate {
    /// Any observable property of the snapshot changed this call.
    pub result_changed: bool,
    /// True only on the `finalize` call's update.
    pub is_final: bool,
    /// Monotonic snapshot revision; diff against the previous value.
    pub revision: i32,
    /// Total audio received since begin (ms).
    pub input_received_ms: i64,
    /// Family-reported audio progress / drain hint (ms).
    pub audio_committed_ms: i64,
    /// Audio still buffered inside the family's streaming state (ms).
    pub buffered_ms: i64,
    /// `committed_text` changed this call.
    pub committed_changed: bool,
    /// `tentative_text` changed this call.
    pub tentative_changed: bool,
    /// The stream VAD is in speech after the latest frame (hangover included).
    /// Live only with `StreamOptions::enable_vad`.
    pub vad_speaking: bool,
    /// Speech time since the stream began, hangover included (ms).
    pub vad_speech_ms: u64,
    /// Earshot speech probability [0.0, 1.0] of the latest 16 ms frame.
    pub vad_last_score: f32,
    /// RMS level of the latest 16 ms frame in dBFS (-120 for digital silence,
    /// -100 until a frame has been scored).
    pub audio_level_dbfs: f32,
}

/// A UI-facing snapshot of the stream's text, fully owned.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(default)
)]
pub struct StreamText {
    /// The raw current model hypothesis (authoritative; may rewrite anywhere).
    pub full: String,
    /// The append-only, flicker-free display/input prefix.
    pub committed: String,
    /// The volatile raw suffix after the committed prefix.
    pub tentative: String,
}

impl StreamText {
    /// `committed + tentative` — the flicker-free render most UIs want.
    pub fn display(&self) -> String {
        format!("{}{}", self.committed, self.tentative)
    }
}
