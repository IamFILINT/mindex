//! Model: tokenizer + encoder + decision head assembled from pieces.

use crate::decision::{run_decision_with_options, DecisionHead, OptionEmbeddings};
use crate::encoder::{Encoder, LayerNorm};
use crate::state::{DecisionResult, Question, State};
use crate::tensor::{Embedding, Linear, Tensor};
use crate::tokenizer::Tokenizer;
use rand::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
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
    pub option_cache: std::cell::RefCell<HashMap<String, Vec<f32>>>,
}

impl Model {
    pub fn new(config: ModelConfig, rng: &mut impl RngCore, tok: Tokenizer) -> Self {
        let embedding = Embedding::new(config.vocab_size, config.dim, rng);
        let pos_embedding = Tensor::random(vec![config.max_seq, config.dim], rng);
        let encoder = Encoder::new(config.num_layers, config.dim, config.num_heads, config.hidden, rng);
        let head = DecisionHead::new(config.dim, config.num_choices, rng);
        let mlm_head = Linear::new(config.vocab_size, config.dim, rng);
        Model { config, embedding, pos_embedding, encoder, head, mlm_head, tok, option_cache: std::cell::RefCell::new(HashMap::new()) }
    }

    pub fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    /// Resize choice projection to accommodate more routes.
    /// Returns the number of new routes added.
    pub fn ensure_choice_capacity(&mut self, needed: usize) -> usize {
        if needed <= self.config.num_choices {
            return 0;
        }
        let dim = self.config.dim;
        let old_nc = self.config.num_choices;
        let new_nc = needed;
        
        // Resize choice_proj weight: [old_nc * dim] -> [new_nc * dim]
        let mut new_weight = vec![0.0f32; new_nc * dim];
        for i in 0..old_nc {
            for d in 0..dim {
                new_weight[i * dim + d] = self.head.choice_proj.weight.data[i * dim + d];
            }
        }
        // Initialize new rows with small random values
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        for i in old_nc..new_nc {
            for d in 0..dim {
                new_weight[i * dim + d] = rng.gen_range(-0.01..0.01);
            }
        }
        self.head.choice_proj.weight.data = new_weight;
        self.head.choice_proj.weight.shape = vec![new_nc, dim];
        
        // Resize bias
        let mut new_bias = vec![0.0f32; new_nc];
        for i in 0..old_nc {
            new_bias[i] = self.head.choice_proj.bias.data[i];
        }
        self.head.choice_proj.bias.data = new_bias;
        self.head.choice_proj.bias.shape = vec![new_nc];
        
        self.config.num_choices = new_nc;
        new_nc - old_nc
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
        let mut options: OptionEmbeddings = HashMap::new();
        for q in questions {
            if let crate::state::Question::Choice { choices, .. } = q {
                for c in choices {
                    let key = c.replace('_', " ").to_lowercase();
                    if !options.contains_key(&key) {
                        let emb = self.option_embedding(&key);
                        options.insert(key, emb);
                    }
                }
            }
        }
        run_decision_with_options(state, questions, &encoder_out, &self.head, &options)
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
    // Repair choice-layer shapes if an older checkpoint resized data only.
    let nc = model.config.num_choices;
    let dim = model.config.dim;
    if model.head.choice_proj.weight.data.len() == nc * dim {
        model.head.choice_proj.weight.shape = vec![nc, dim];
    }
    if model.head.choice_proj.bias.data.len() == nc {
        model.head.choice_proj.bias.shape = vec![nc];
    }
    // Migrate old scalar score head [1, dim] (score = tanh(s) + 1) to 3 ordered logits.
    // logits = [-s - t, 0, s - t] keeps the same thresholds at s = +-atanh(0.5).
    if model.head.score_proj.weight.data.len() == dim {
        let old_w = model.head.score_proj.weight.data.clone();
        let old_b = model.head.score_proj.bias.data[0];
        let t = 0.5f32.atanh();
        let mut new_w = vec![0.0f32; 3 * dim];
        for d in 0..dim {
            new_w[d] = -old_w[d];
            new_w[2 * dim + d] = old_w[d];
        }
        model.head.score_proj.weight.data = new_w;
        model.head.score_proj.weight.shape = vec![3, dim];
        model.head.score_proj.bias.data = vec![-old_b - t, 0.0, old_b - t];
        model.head.score_proj.bias.shape = vec![3];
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
    #[serde(default)]
    query_proj: Option<LinearWeights>,
    #[serde(default)]
    pool_proj: Option<LinearWeights>,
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
        query_proj: Some(linear_weights(&h.query_proj)),
        pool_proj: Some(linear_weights(&h.pool_proj)),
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
    match weights.query_proj {
        Some(w) => apply_linear(&mut head.query_proj, w),
        None => {
            // Older checkpoints have no option-text residual.
            head.query_proj.weight.data.iter_mut().for_each(|v| *v = 0.0);
            head.query_proj.bias.data.iter_mut().for_each(|v| *v = 0.0);
        }
    }
    match weights.pool_proj {
        Some(w) => apply_linear(&mut head.pool_proj, w),
        None => {
            // Older checkpoints have no attention gate: use plain mean pooling.
            head.pool_proj.weight.data.iter_mut().for_each(|v| *v = 0.0);
            head.pool_proj.bias.data.iter_mut().for_each(|v| *v = 0.0);
        }
    }
}

fn apply_linear(l: &mut Linear, w: LinearWeights) {
    l.weight = w.weight;
    l.bias = w.bias;
}

fn apply_layernorm(l: &mut LayerNorm, w: LayerNormWeights) {
    l.weight = w.weight;
    l.bias = w.bias;
}

/// Labeled training example for supervised decision-head training.
#[derive(Debug, Clone)]
pub struct LabeledExample {
    pub text: String,
    pub needs_human: f32,   // 0.0 or 1.0
    pub priority: String,   // "low" | "medium" | "high"
    pub route: String,      // team name
}

/// Simple SGD trainer for the decision head only (encoder frozen).
/// Reuses existing forward passes — no custom backprop needed.
pub struct DecisionTrainer {
    pub lr: f32,
    pub epochs: usize,
    pub batch_size: usize,
}

impl Default for DecisionTrainer {
    fn default() -> Self {
        DecisionTrainer { lr: 1e-2, epochs: 30, batch_size: 16 }
    }
}

impl Model {
    /// Cached encoder mean-pool embedding for an option text (inference).
    pub fn option_embedding(&self, key: &str) -> Vec<f32> {
        if let Some(v) = self.option_cache.borrow().get(key) {
            return v.clone();
        }
        let v = self.encode_pooled(key);
        self.option_cache.borrow_mut().insert(key.to_string(), v.clone());
        v
    }

    /// Encode text and return mean-pooled representation [dim].
    /// Encoder is frozen (read-only).
    pub(crate) fn encode_pooled(&self, text: &str) -> Vec<f32> {
        let ids = self.tok.encode(text);
        let seq = ids.len().min(self.config.max_seq);
        if seq == 0 {
            return vec![0.0; self.config.dim];
        }
        let ids: Vec<usize> = ids.iter().take(seq).copied().collect();
        match self.forward(&ids) {
            Ok(out) => self.head.pool(&out).data,
            Err(_) => vec![0.0; self.config.dim],
        }
    }

    /// Train the decision head on labeled examples (encoder frozen).
    /// Returns per-epoch loss values.
    pub fn train_decision_head(
        &mut self,
        examples: &[LabeledExample],
        trainer: &DecisionTrainer,
        rng: &mut impl RngCore,
    ) -> Vec<f32> {
        use rand::seq::SliceRandom;

        // Collect route vocabulary from labels
        let mut routes: Vec<String> = examples.iter().map(|e| e.route.clone()).collect();
        routes.sort();
        routes.dedup();
        let route_to_idx: std::collections::HashMap<String, usize> =
            routes.iter().enumerate().map(|(i, r)| (r.clone(), i)).collect();
        let priority_levels = ["low", "medium", "high"];

        // Ensure choice projection can handle all routes
        self.ensure_choice_capacity(routes.len());

        // Pre-encode all examples once (encoder frozen)
        let encoded: Vec<Vec<f32>> = examples.iter().map(|e| self.encode_pooled(&e.text)).collect();
        // Option-text embeddings for the learned residual on choice logits.
        let option_embs: Vec<Vec<f32>> = routes.iter()
            .map(|r| self.encode_pooled(&r.replace('_', " ").to_lowercase()))
            .collect();
        let inv_sqrt_dim = 1.0 / (self.config.dim.max(1) as f32).sqrt();

        let dim = self.config.dim;
        let mut losses = Vec::new();

        for _epoch in 0..trainer.epochs {
            let mut shuffled: Vec<usize> = (0..examples.len()).collect();
            shuffled.shuffle(rng);
            let mut epoch_loss = 0.0f32;
            let mut count = 0usize;

            for batch in shuffled.chunks(trainer.batch_size) {
                let mut batch_loss = 0.0f32;

                for &idx in batch {
                    let ex = &examples[idx];
                    let pooled = &encoded[idx];

                    // Label smoothing keeps predicted probabilities calibrated.
                    // needs_human is very unbalanced, so it gets no smoothing.
                    let route_smooth = 0.05f32;
                    let score_smooth = 0.05f32;

                    // --- noul (needs_human) ---
                    let logit = dot(pooled, &self.head.noul_proj.weight.data) + self.head.noul_proj.bias.data[0];
                    let pred = 1.0 / (1.0 + (-logit).exp());
                    let target = ex.needs_human.clamp(0.0, 1.0);
                    let p = pred.clamp(1e-7, 1.0 - 1e-7);
                    let loss = -(target * p.ln() + (1.0 - target) * (1.0 - p).ln());
                    batch_loss += loss;
                    // grad wrt logit: (pred - target)
                    let dlogit = (pred - target).clamp(-1.0, 1.0);
                    if dlogit.is_finite() {
                        // SGD update: W -= lr * dlogit * pooled
                        for d in 0..dim {
                            if pooled[d].is_finite() {
                                self.head.noul_proj.weight.data[d] -= trainer.lr * dlogit * pooled[d];
                            }
                        }
                        self.head.noul_proj.bias.data[0] -= trainer.lr * dlogit;
                    }

                    // --- priority score (3 ordered classes, probability distribution) ---
                    let nscore = 3usize;
                    let mut slogits = vec![0.0f32; nscore];
                    for c in 0..nscore {
                        slogits[c] = dot(pooled, &self.head.score_proj.weight.data[c * dim..(c + 1) * dim])
                            + self.head.score_proj.bias.data[c];
                    }
                    let smax = slogits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sprobs = vec![0.0f32; nscore];
                    let mut ssum = 0.0f32;
                    for c in 0..nscore { sprobs[c] = (slogits[c] - smax).exp(); ssum += sprobs[c]; }
                    for c in 0..nscore { sprobs[c] /= ssum; }
                    let sidx = priority_levels.iter().position(|p| *p == ex.priority).unwrap_or(1);
                    let sm_target = |c: usize| (1.0 - score_smooth) * if c == sidx { 1.0 } else { 0.0 } + score_smooth / nscore as f32;
                    let sloss: f32 = (0..nscore).map(|c| -sm_target(c) * sprobs[c].max(1e-9).ln()).sum();
                    batch_loss += sloss;
                    for c in 0..nscore {
                        let g = sprobs[c] - sm_target(c);
                        for d in 0..dim {
                            self.head.score_proj.weight.data[c * dim + d] -= trainer.lr * g * pooled[d];
                        }
                        self.head.score_proj.bias.data[c] -= trainer.lr * g;
                    }

                    // --- route choice (classifier logits + option-text residual) ---
                    let nc = self.config.num_choices;
                    let mut q = vec![0.0f32; dim];
                    for j in 0..dim {
                        let mut acc = self.head.query_proj.bias.data[j];
                        let row = &self.head.query_proj.weight.data[j * dim..(j + 1) * dim];
                        for d in 0..dim { acc += row[d] * pooled[d]; }
                        q[j] = acc;
                    }
                    let mut logits = vec![0.0f32; nc];
                    for c in 0..nc {
                        let mut lg = dot(pooled, &self.head.choice_proj.weight.data[c * dim..])
                            + self.head.choice_proj.bias.data[c];
                        if let Some(e) = option_embs.get(c) {
                            let ex: f32 = q.iter().zip(e.iter()).map(|(a, b)| a * b).sum();
                            lg += ex * inv_sqrt_dim;
                        }
                        logits[c] = lg;
                    }
                    // softmax
                    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0.0f32;
                    for c in 0..nc { logits[c] = (logits[c] - mx).exp(); sum += logits[c]; }
                    for c in 0..nc { logits[c] /= sum; }

                    let tidx = route_to_idx.get(&ex.route).copied().unwrap_or(0);
                    let r_target = |c: usize| (1.0 - route_smooth) * if c == tidx { 1.0 } else { 0.0 } + route_smooth / nc as f32;
                    let rloss: f32 = (0..nc).map(|c| -r_target(c) * logits[c].max(1e-9).ln()).sum();
                    batch_loss += rloss;

                    // grad: softmax - smoothed onehot
                    let mut dq = vec![0.0f32; dim];
                    for c in 0..nc {
                        let g = logits[c] - r_target(c);
                        for d in 0..dim {
                            self.head.choice_proj.weight.data[c * dim + d] -= trainer.lr * g * pooled[d];
                        }
                        self.head.choice_proj.bias.data[c] -= trainer.lr * g;
                        if let Some(e) = option_embs.get(c) {
                            let ge = g * inv_sqrt_dim;
                            for j in 0..dim { dq[j] += ge * e[j]; }
                        }
                    }
                    for j in 0..dim {
                        let dj = dq[j];
                        let row = &mut self.head.query_proj.weight.data[j * dim..(j + 1) * dim];
                        for d in 0..dim { row[d] -= trainer.lr * dj * pooled[d]; }
                        self.head.query_proj.bias.data[j] -= trainer.lr * dj;
                    }
                }

                epoch_loss += batch_loss / batch.len().max(1) as f32;
                count += 1;
            }
            losses.push(epoch_loss / count.max(1) as f32);
        }
        losses
    }

    /// Parse a labeled line with named fields in any order:
    /// "text || needs_human:1.0 || priority:high || route:engineering"
    pub fn parse_labeled_line(line: &str) -> Option<LabeledExample> {
        let parts: Vec<&str> = line.split("||").map(|s| s.trim()).collect();
        if parts.len() < 2 { return None; }
        let text = parts[0].to_string();
        let mut needs_human: Option<f32> = None;
        let mut priority: Option<String> = None;
        let mut route: Option<String> = None;
        for part in &parts[1..] {
            if let Some((key, value)) = part.split_once(':') {
                let value = value.trim();
                match key.trim() {
                    "needs_human" => needs_human = value.parse().ok(),
                    "priority" => priority = Some(value.to_string()),
                    "route" => route = Some(value.to_string()),
                    _ => {}
                }
            }
        }
        Some(LabeledExample { text, needs_human: needs_human?, priority: priority?, route: route? })
    }

    pub fn load_labeled_file(path: &Path) -> Vec<LabeledExample> {
        std::fs::read_to_string(path)
            .unwrap_or_default()
            .lines()
            .filter_map(|l| Self::parse_labeled_line(l))
            .collect()
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}
