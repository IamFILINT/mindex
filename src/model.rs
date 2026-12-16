//! Model: tokenizer + encoder + decision head assembled from pieces.

use crate::decision::{run_decision, DecisionHead};
use crate::encoder::{Encoder, LayerNorm};
use crate::state::{DecisionResult, Question, State};
use crate::tensor::{Embedding, Linear, Tensor};
use crate::tokenizer::Tokenizer;
use rand::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub dim: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub hidden: usize,
    pub max_seq: usize,
    pub num_choices: usize,
}

impl Default for ModelConfig {
    fn default() -> Self {
        ModelConfig { vocab_size: 512, dim: 128, num_layers: 2, num_heads: 4, hidden: 256, max_seq: 64, num_choices: 8 }
    }
}

pub struct Model {
    pub config: ModelConfig,
    pub embedding: Embedding,
    pub pos_embedding: Tensor,       // [max_seq, dim]
    pub encoder: Encoder,
    pub head: DecisionHead,
    pub mlm_head: Linear,            // [vocab, dim] masked-language-model head
    pub tok: Tokenizer,
}

impl Model {
    pub fn new(config: ModelConfig, rng: &mut impl RngCore, tok: Tokenizer) -> Self {
        let embedding = Embedding::new(config.vocab_size, config.dim, rng);
        let pos_embedding = Tensor::random(vec![config.max_seq, config.dim], rng);
        let encoder = Encoder::new(config.num_layers, config.dim, config.num_heads, config.hidden, rng);
        let head = DecisionHead::new(config.dim, config.num_choices, rng);
        let mlm_head = Linear::new(config.vocab_size, config.dim, rng);
        Model { config, embedding, pos_embedding, encoder, head, mlm_head, tok }
    }

    pub fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    pub fn encode_text(&self, text: &str) -> Vec<usize> {
        self.tok.encode(text)
    }

    /// Forward pass: text -> encoder output [seq, dim].
    pub fn forward(&self, ids: &[usize]) -> Result<Tensor, crate::tensor::TensorError> {
        let seq = ids.len().min(self.config.max_seq);
        let ids: Vec<usize> = ids.iter().take(seq).copied().collect();
        let emb = self.embedding.forward(&ids); // [seq, dim]
        let mut out = emb.add(&self.pos_embedding.slice_rows(seq)?)?;
        out = self.encoder.forward(&out)?;
        Ok(out)
    }

    /// Decision over state + questions.
    pub fn decide(&self, state: &State, questions: &[Question]) -> DecisionResult {
        let ids = match &state.entry {
            crate::state::Entry::Text(t) => self.encode_text(t),
            crate::state::Entry::Json(v) => self.encode_text(&v.to_string()),
            crate::state::Entry::Array(arr) => self.encode_text(&arr.join(" ")),
        };
        let encoder_out = self.forward(&ids).expect("forward");
        run_decision(state, questions, &encoder_out, &self.head)
    }
}

impl Tensor {
    pub fn slice_rows(&self, n: usize) -> Result<Tensor, crate::tensor::TensorError> {
        if self.rank() != 2 {
            return Err(crate::tensor::TensorError::ShapeMismatch { expected: vec![2], got: vec![self.rank()] });
        }
        let dim = self.shape[1];
        let n = n.min(self.shape[0]);
        let mut data = Vec::with_capacity(n * dim);
        for i in 0..n {
            for d in 0..dim {
                data.push(self.data[i * dim + d]);
            }
        }
        Ok(Tensor { shape: vec![n, dim], data })
    }
}

pub fn save_model<P: AsRef<Path>>(model: &Model, dir: P) -> Result<(), std::io::Error> {
    let dir = dir.as_ref();
    std::fs::create_dir_all(dir)?;
    let cfg = serde_json::to_string_pretty(&model.config).map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
    std::fs::write(dir.join("model.json"), cfg)?;
    model.tok.save(dir.join("vocab")).map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
    // Save weights as simple json (tiny models only; for large models shard into bin files)
    let w = serde_json::to_string_pretty(&model_weights(model)).map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
    std::fs::write(dir.join("weights.json"), w)?;
    Ok(())
}

pub fn load_model<P: AsRef<Path>>(dir: P) -> Result<Model, std::io::Error> {
    let dir = dir.as_ref();
    let cfg: ModelConfig = serde_json::from_str(&std::fs::read_to_string(dir.join("model.json")).map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
    let tok = Tokenizer::load(dir.join("vocab").join("tokenizer.json")).map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
    let rng = &mut rand::rngs::StdRng::seed_from_u64(0);
    let mut model = Model::new(cfg, rng, tok);
    // Load weights if present
    if let Ok(w) = std::fs::read_to_string(dir.join("weights.json")) {
        let weights: ModelWeights = serde_json::from_str(&w).map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        apply_weights(&mut model, weights);
    }
    Ok(model)
}

#[derive(Serialize, Deserialize)]
pub struct EncoderWeights {
    layers: Vec<LayerWeights>,
}

#[derive(Serialize, Deserialize)]
pub struct LayerWeights {
    q_proj: LinearWeights,
    k_proj: LinearWeights,
    v_proj: LinearWeights,
    out_proj: LinearWeights,
    w1: LinearWeights,
    w2: LinearWeights,
    ln1: LayerNormWeights,
    ln2: LayerNormWeights,
}

#[derive(Serialize, Deserialize)]
pub struct LinearWeights {
    weight: Tensor,
    bias: Tensor,
}

#[derive(Serialize, Deserialize)]
pub struct LayerNormWeights {
    weight: Tensor,
    bias: Tensor,
}

#[derive(Serialize, Deserialize)]
pub struct ModelWeights {
    embedding: Tensor,
    pos_embedding: Tensor,
    encoder: EncoderWeights,
    head: HeadWeights,
    mlm_head: Tensor,
}

#[derive(Serialize, Deserialize)]
pub struct HeadWeights {
    thought_proj: LinearWeights,
    action_proj: LinearWeights,
    noul_proj: LinearWeights,
    choice_proj: LinearWeights,
    score_proj: LinearWeights,
}

fn model_weights(model: &Model) -> ModelWeights {
    ModelWeights {
        embedding: model.embedding.weight.clone(),
        pos_embedding: model.pos_embedding.clone(),
        encoder: encoder_weights(&model.encoder),
        head: head_weights(&model.head),
        mlm_head: model.mlm_head.weight.clone(),
    }
}

pub fn encoder_weights(enc: &Encoder) -> EncoderWeights {
    EncoderWeights {
        layers: enc.layers.iter().map(|l| LayerWeights {
            q_proj: linear_weights(&l.attention.q_proj),
            k_proj: linear_weights(&l.attention.k_proj),
            v_proj: linear_weights(&l.attention.v_proj),
            out_proj: linear_weights(&l.attention.out_proj),
            w1: linear_weights(&l.feed_forward.w1),
            w2: linear_weights(&l.feed_forward.w2),
            ln1: layernorm_weights(&l.ln1),
            ln2: layernorm_weights(&l.ln2),
        }).collect(),
    }
}

pub fn head_weights(h: &DecisionHead) -> HeadWeights {
    HeadWeights {
        thought_proj: linear_weights(&h.thought_proj),
        action_proj: linear_weights(&h.action_proj),
        noul_proj: linear_weights(&h.noul_proj),
        choice_proj: linear_weights(&h.choice_proj),
        score_proj: linear_weights(&h.score_proj),
    }
}

fn linear_weights(l: &Linear) -> LinearWeights {
    LinearWeights { weight: l.weight.clone(), bias: l.bias.clone() }
}

fn layernorm_weights(l: &LayerNorm) -> LayerNormWeights {
    LayerNormWeights { weight: l.weight.clone(), bias: l.bias.clone() }
}

fn apply_weights(model: &mut Model, weights: ModelWeights) {
    model.embedding.weight = weights.embedding;
    model.pos_embedding = weights.pos_embedding;
    model.mlm_head.weight = weights.mlm_head;
    apply_encoder_weights(&mut model.encoder, weights.encoder);
    apply_head_weights(&mut model.head, weights.head);
}

pub fn apply_encoder_weights(enc: &mut Encoder, weights: EncoderWeights) {
    for (layer, w) in enc.layers.iter_mut().zip(weights.layers) {
        apply_linear(&mut layer.attention.q_proj, w.q_proj);
        apply_linear(&mut layer.attention.k_proj, w.k_proj);
        apply_linear(&mut layer.attention.v_proj, w.v_proj);
        apply_linear(&mut layer.attention.out_proj, w.out_proj);
        apply_linear(&mut layer.feed_forward.w1, w.w1);
        apply_linear(&mut layer.feed_forward.w2, w.w2);
        apply_layernorm(&mut layer.ln1, w.ln1);
        apply_layernorm(&mut layer.ln2, w.ln2);
    }
}

pub fn apply_head_weights(head: &mut DecisionHead, weights: HeadWeights) {
    apply_linear(&mut head.thought_proj, weights.thought_proj);
    apply_linear(&mut head.action_proj, weights.action_proj);
    apply_linear(&mut head.noul_proj, weights.noul_proj);
    apply_linear(&mut head.choice_proj, weights.choice_proj);
    apply_linear(&mut head.score_proj, weights.score_proj);
}

fn apply_linear(l: &mut Linear, w: LinearWeights) {
    l.weight = w.weight;
    l.bias = w.bias;
}

fn apply_layernorm(l: &mut LayerNorm, w: LayerNormWeights) {
    l.weight = w.weight;
    l.bias = w.bias;
}
