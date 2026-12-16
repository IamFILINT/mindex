//! State and question schema (Jeval-style: state + typed questions, parallel answers).
//! Everything is serializable to files so pieces can be swapped independently.

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Error, Debug)]
pub enum StateError {
    #[error("unknown question type: {0}")]
    UnknownQuestionType(String),
    #[error("missing choices for question {0}")]
    MissingChoices(String),
}

/// Shared input context consumed by every question in one request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Entry {
    Text(String),
    Json(serde_json::Value),
    Array(Vec<String>),
}

impl Entry {
    pub fn text(s: impl Into<String>) -> Self {
        Entry::Text(s.into())
    }
    pub fn json(v: serde_json::Value) -> Self {
        Entry::Json(v)
    }
    pub fn array(v: Vec<String>) -> Self {
        Entry::Array(v)
    }
}

/// One shared state for all questions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct State {
    pub entry: Entry,
}

impl State {
    pub fn text(s: impl Into<String>) -> Self {
        State { entry: Entry::Text(s.into()) }
    }
    pub fn json(v: serde_json::Value) -> Self {
        State { entry: Entry::Json(v) }
    }
}

/// A typed question over the shared state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Question {
    /// Yes/no judgment. Returns probability of "true".
    Noul {
        id: String,
        instructions: String,
        criteria_true: Option<Entry>,
        criteria_false: Option<Entry>,
    },
    /// Pick one from an unordered list. Returns probabilities + selected choice.
    Choice {
        id: String,
        instructions: String,
        choices: Vec<String>,
    },
    /// Rate against an ordered scale. Returns probability-weighted score.
    Score {
        id: String,
        instructions: String,
        levels: Vec<String>,
    },
    /// Internal thinking trace used by the hybrid thinking chain.
    Thinking {
        id: String,
        instructions: String,
    },
}

impl Question {
    pub fn noul(id: impl Into<String>, instructions: impl Into<String>) -> Self {
        Question::Noul {
            id: id.into(),
            instructions: instructions.into(),
            criteria_true: None,
            criteria_false: None,
        }
    }
    pub fn choice(id: impl Into<String>, instructions: impl Into<String>, choices: Vec<String>) -> Self {
        Question::Choice {
            id: id.into(),
            instructions: instructions.into(),
            choices,
        }
    }
    pub fn score(id: impl Into<String>, instructions: impl Into<String>, levels: Vec<String>) -> Self {
        Question::Score {
            id: id.into(),
            instructions: instructions.into(),
            levels,
        }
    }
    pub fn thinking(id: impl Into<String>, instructions: impl Into<String>) -> Self {
        Question::Thinking {
            id: id.into(),
            instructions: instructions.into(),
        }
    }

    pub fn id(&self) -> &str {
        match self {
            Question::Noul { id, .. } => id,
            Question::Choice { id, .. } => id,
            Question::Score { id, .. } => id,
            Question::Thinking { id, .. } => id,
        }
    }

    pub fn question_type(&self) -> &'static str {
        match self {
            Question::Noul { .. } => "noul",
            Question::Choice { .. } => "choice",
            Question::Score { .. } => "score",
            Question::Thinking { .. } => "thinking",
        }
    }
}

/// A single answered question with calibrated output.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Answer {
    Noul {
        id: String,
        /// P(true) in [0, 1].
        noul: f32,
        confidence: f32,
    },
    Choice {
        id: String,
        selected: String,
        probabilities: Vec<(String, f32)>,
        confidence: f32,
    },
    Score {
        id: String,
        score: f32,
        legend: Vec<String>,
        probabilities: Vec<(String, f32)>,
        confidence: f32,
    },
    Thinking {
        id: String,
        thought: String,
        confidence: f32,
    },
}

impl Answer {
    pub fn id(&self) -> &str {
        match self {
            Answer::Noul { id, .. } => id,
            Answer::Choice { id, .. } => id,
            Answer::Score { id, .. } => id,
            Answer::Thinking { id, .. } => id,
        }
    }
}

/// Result of a full request: one answer per question, answered in parallel.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionResult {
    pub answers: Vec<Answer>,
    pub elapsed_ms: u64,
    pub thinking: Option<String>,
}
