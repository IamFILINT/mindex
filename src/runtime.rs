//! Runtime: assembles file-based pieces into a runnable model and executes decisions.

use crate::model::{Model, ModelConfig};
use crate::pieces::PieceSet;
use crate::state::{Answer, DecisionResult, Question, State};
use crate::tokenizer::Tokenizer;
use rand::prelude::*;
use std::fs;
use thiserror::Error;

#[derive(Error, Debug)]
pub enum RuntimeError {
    #[error("pieces: {0}")]
    Pieces(#[from] crate::pieces::PiecesError),
    #[error("tensor: {0}")]
    Tensor(#[from] crate::tensor::TensorError),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("missing piece: {0}")]
    MissingPiece(String),
}

pub struct Runtime {
    pub model: crate::model::Model,
}

impl Runtime {
    pub fn from_pieces(set: &PieceSet) -> Result<Self, RuntimeError> {
        let tok_piece = set.get("tokenizer").ok_or_else(|| RuntimeError::MissingPiece("tokenizer".into()))?;
        let enc_piece = set.get("encoder").ok_or_else(|| RuntimeError::MissingPiece("encoder".into()))?;
        let head_piece = set.get("head").ok_or_else(|| RuntimeError::MissingPiece("head".into()))?;

        // Prefer the coherent full bundle when it is present.
        if let Some(root) = tok_piece.dir.parent() {
            let full_dir = root.join("full");
            if full_dir.join("model.json").exists() {
                let model = crate::model::load_model(&full_dir).map_err(RuntimeError::Io)?;
                return Ok(Runtime { model });
            }
        }

        let tok = Tokenizer::load(tok_piece.dir.join("vocab").join("tokenizer.json"))
            .map_err(|e| RuntimeError::Io(std::io::Error::new(std::io::ErrorKind::Other, e)))?;

        let enc_cfg: serde_json::Value = serde_json::from_str(&fs::read_to_string(enc_piece.dir.join("config.json"))?)
            .map_err(|e| RuntimeError::Io(std::io::Error::new(std::io::ErrorKind::Other, e)))?;
        let params = &enc_cfg["params"];
        let dim = params["dim"].as_u64().or_else(|| enc_cfg["dim"].as_u64()).unwrap_or(128) as usize;
        let num_layers = params["num_layers"].as_u64().or_else(|| enc_cfg["num_layers"].as_u64()).unwrap_or(2) as usize;
        let num_heads = params["num_heads"].as_u64().or_else(|| enc_cfg["num_heads"].as_u64()).unwrap_or(4) as usize;
        let hidden = params["hidden"].as_u64().or_else(|| enc_cfg["hidden"].as_u64()).unwrap_or(256) as usize;

        let head_cfg: serde_json::Value = serde_json::from_str(&fs::read_to_string(head_piece.dir.join("config.json"))?)
            .map_err(|e| RuntimeError::Io(std::io::Error::new(std::io::ErrorKind::Other, e)))?;
        let head_params = &head_cfg["params"];
        let num_choices = head_params["num_choices"].as_u64().or_else(|| head_cfg["num_choices"].as_u64()).unwrap_or(8) as usize;

        let vocab_size = tok.vocab_size();
        let max_seq = 64;

        let rng = &mut StdRng::seed_from_u64(0);
        let mut model = Model::new(ModelConfig { vocab_size, dim, num_layers, num_heads, hidden, max_seq, num_choices }, rng, tok.clone());

        // Load piece weights when present.
        if let Ok(txt) = fs::read_to_string(enc_piece.dir.join("weights.json")) {
            if let Ok(w) = serde_json::from_str::<crate::model::EncoderWeights>(&txt) {
                crate::model::apply_encoder_weights(&mut model.encoder, w);
            }
        }
        if let Ok(txt) = fs::read_to_string(head_piece.dir.join("weights.json")) {
            if let Ok(w) = serde_json::from_str::<crate::model::HeadWeights>(&txt) {
                crate::model::apply_head_weights(&mut model.head, w);
            }
        }

        Ok(Runtime { model })
    }

    pub fn decide(&self, state: &State, questions: &[Question]) -> DecisionResult {
        self.model.decide(state, questions)
    }

    pub fn think_and_decide(&self, state: &State, questions: &[Question]) -> (Vec<Answer>, Option<String>) {
        let ids = match &state.entry {
            crate::state::Entry::Text(t) => self.model.tok.encode(t),
            crate::state::Entry::Json(v) => self.model.tok.encode(&v.to_string()),
            crate::state::Entry::Array(arr) => self.model.tok.encode(&arr.join(" ")),
        };
        let seq = ids.len().min(self.model.config.max_seq);
        let ids: Vec<usize> = ids.iter().take(seq).copied().collect();
        let emb = self.model.embedding.forward(&ids);
        let mut out = emb.add(&self.model.pos_embedding.slice_rows(seq).unwrap()).unwrap();
        out = self.model.encoder.forward(&out).unwrap();
        self.model.head.think_and_decide(&out, questions).unwrap()
    }
}
