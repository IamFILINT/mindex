//! Error types for the modular-mind runtime.

use thiserror::Error;

#[derive(Error, Debug)]
pub enum Error {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("tensor: {0}")]
    Tensor(#[from] crate::tensor::TensorError),
    #[error("state: {0}")]
    State(#[from] crate::state::StateError),
    #[error("pieces: {0}")]
    Pieces(#[from] crate::pieces::PiecesError),
    #[error("runtime: {0}")]
    Runtime(#[from] crate::runtime::RuntimeError),
    #[error("tokenizer: {0}")]
    Tokenizer(#[from] crate::tokenizer::TokenizerError),
    #[error("serde: {0}")]
    Serde(#[from] serde_json::Error),
}
