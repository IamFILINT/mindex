//! Modular AI runtime.
//!
//! A decision model with an internal thinking chain built from file-based pieces.
//! The same core can act as a pure decision model (Jeval-style typed answers),
//! a small generative LLM, or a hybrid that thinks internally before deciding.

pub mod decision;
pub mod encoder;
pub mod error;
pub mod model;
pub mod pieces;
pub mod runtime;
pub mod state;
pub mod tensor;
pub mod tokenizer;
pub mod train;

pub use decision::DecisionHead;
pub use encoder::{Encoder, LayerNorm};
pub use model::{Model, ModelConfig};
pub use pieces::PieceSet;
pub use runtime::Runtime;
pub use state::{Entry, Question, State};
pub use tensor::Linear;
pub use tokenizer::Tokenizer;
