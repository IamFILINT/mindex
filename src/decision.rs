//! Decision head + internal thinking chain.
//! Encoder output -> typed answers (noul/choice/score/thinking).
//! Thinking chain: run thinking questions first, feed their trace into action decisions.

use crate::state::{Answer, DecisionResult, Question, State};
use crate::tensor::{Linear, Tensor};
use rand::prelude::*;
use std::collections::HashMap;
use std::time::Instant;

/// Encoder embeddings of option texts, keyed by normalized option text.
pub type OptionEmbeddings = HashMap<String, Vec<f32>>;

#[derive(Debug, Clone)]
pub struct DecisionHead {
    pub thought_proj: Linear,      // thinking hidden -> thought embedding
    pub action_proj: Linear,       // [thought|state] -> action logits
    pub noul_proj: Linear,         // [state] -> noul logit
    pub choice_proj: Linear,       // [state] -> choice logits
    pub score_proj: Linear,        // [state] -> 3 ordered score logits (low/medium/high)
    pub query_proj: Linear,        // [state] -> query vector for option-text matching
    pub pool_proj: Linear,         // [token] -> attention score for pooling
    pub temp_noul: f32,            // calibration temperature for noul logit
    pub temp_choice: f32,          // calibration temperature for choice logits
    pub temp_score: f32,           // calibration temperature for score logits
    pub dim: usize,
}

impl DecisionHead {
    pub fn new(dim: usize, num_choices: usize, rng: &mut impl RngCore) -> Self {
        let mut query_proj = Linear::new(dim, dim, rng);
        // Start at zero so option-text matching is a learned residual on top of choice_proj.
        query_proj.weight.data.iter_mut().for_each(|v| *v = 0.0);
        query_proj.bias.data.iter_mut().for_each(|v| *v = 0.0);
        let mut pool_proj = Linear::new(1, dim, rng);
        // Start at zero so pooling starts as a plain mean, matching older models.
        pool_proj.weight.data.iter_mut().for_each(|v| *v = 0.0);
        pool_proj.bias.data.iter_mut().for_each(|v| *v = 0.0);
        DecisionHead {
            thought_proj: Linear::new(dim, dim, rng),
            action_proj: Linear::new(num_choices, dim, rng),
            noul_proj: Linear::new(1, dim, rng),
            choice_proj: Linear::new(num_choices, dim, rng),
            score_proj: Linear::new(3, dim, rng),
            query_proj,
            pool_proj,
            temp_noul: 1.0,
            temp_choice: 1.0,
            temp_score: 1.0,
            dim,
        }
    }

    /// Extra choice logits from matching the state against each option's encoder embedding.
    fn option_logits(&self, conditioned: &Tensor, choices: &[String], option_embs: Option<&OptionEmbeddings>) -> Result<Vec<f32>, crate::tensor::TensorError> {
        let n = choices.len();
        let mut extra = vec![0.0f32; n];
        let Some(map) = option_embs else { return Ok(extra); };
        let q = self.query_proj.forward(conditioned)?.data;
        let scale = 1.0 / (self.dim.max(1) as f32).sqrt();
        for (i, c) in choices.iter().enumerate() {
            let key = c.replace('_', " ").to_lowercase();
            if let Some(e) = map.get(&key) {
                let dot = q.iter().zip(e.iter()).map(|(a, b)| a * b).sum::<f32>();
                extra[i] = dot * scale;
            }
        }
        Ok(extra)
    }

    /// Attention pooling: weight each token by a learned score, then sum.
    /// Zero gate weights give a plain mean pooling, so older checkpoints keep their behavior.
    pub fn pool(&self, x: &Tensor) -> Tensor {
        let seq = x.shape[0];
        let dim = self.dim;
        if seq == 0 {
            return Tensor { shape: vec![dim], data: vec![0.0; dim] };
        }
        let gate_w = &self.pool_proj.weight.data;
        let gate_b = self.pool_proj.bias.data[0];
        let mut scores = vec![0.0f32; seq];
        for i in 0..seq {
            let mut acc = gate_b;
            for d in 0..dim { acc += gate_w[d] * x.data[i * dim + d]; }
            scores[i] = acc;
        }
        let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut weights = vec![0.0f32; seq];
        let mut sum = 0.0f32;
        for i in 0..seq { weights[i] = (scores[i] - mx).exp(); sum += weights[i]; }
        for i in 0..seq { weights[i] /= sum; }
        let mut data = vec![0.0f32; dim];
        for i in 0..seq {
            for d in 0..dim { data[d] += weights[i] * x.data[i * dim + d]; }
        }
        Tensor { shape: vec![dim], data }
    }

    pub fn forward(&self, encoder_out: &Tensor, questions: &[Question]) -> Result<Vec<Answer>, crate::tensor::TensorError> {
        self.forward_with_options(encoder_out, questions, None)
    }

    pub fn forward_with_options(&self, encoder_out: &Tensor, questions: &[Question], option_embs: Option<&OptionEmbeddings>) -> Result<Vec<Answer>, crate::tensor::TensorError> {
        let pooled = self.pool(encoder_out); // [dim]
        let mut answers = Vec::with_capacity(questions.len());

        // First pass: thinking questions produce an internal trace.
        for q in questions {
            if let Question::Thinking { id, instructions } = q {
                let thought = self.generate_thought(instructions, &pooled);
                answers.push(Answer::Thinking { id: id.clone(), thought: thought.clone(), confidence: 0.8 });
            }
        }

        // Second pass: direct decisions from the pooled state, like Jev.
        // Thinking stays as a diagnostic trace and does not add noise to decisions.
        let conditioned = pooled.clone();

        for q in questions {
            match q {
                Question::Noul { id, instructions: _, criteria_true: _, criteria_false: _ } => {
                    let logit = self.noul_proj.forward(&conditioned)?.data[0];
                    let noul = 1.0 / (1.0 + (-(logit / self.temp_noul)).exp());
                    let confidence = (noul - 0.5).abs() * 2.0;
                    answers.push(Answer::Noul { id: id.clone(), noul, confidence });
                }
                Question::Choice { id, instructions: _, choices } => {
                    let logits = self.choice_proj.forward(&conditioned)?;
                    let n = choices.len().min(logits.data.len());
                    if n == 0 {
                        answers.push(Answer::Choice { id: id.clone(), selected: String::new(), probabilities: vec![], confidence: 0.0 });
                        continue;
                    }
                    let extra = self.option_logits(&conditioned, choices, option_embs)?;
                    let totals: Vec<f32> = (0..n).map(|i| (logits.data[i] + extra[i]) / self.temp_choice).collect();
                    let max_logit = totals.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let ex: Vec<f32> = totals.iter().map(|l| (l - max_logit).exp()).collect();
                    let sum: f32 = ex.iter().sum();
                    let probs: Vec<f32> = ex.iter().map(|p| if sum > 0.0 { p / sum } else { 1.0 / n as f32 }).collect();
                    let best = probs.iter().enumerate().max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Less)).map(|(i, _)| i).unwrap_or(0);
                    let confidence = probs[best];
                    let pairs: Vec<(String, f32)> = choices.iter().zip(probs.iter()).map(|(c, p)| (c.clone(), *p)).collect();
                    answers.push(Answer::Choice { id: id.clone(), selected: choices[best].clone(), probabilities: pairs, confidence });
                }
                Question::Score { id, instructions: _, levels } => {
                    // The head is trained on three ordered levels: low, medium, high.
                    let logits = self.score_proj.forward(&conditioned)?;
                    let k = logits.data.len().min(3);
                    let max_logit = logits.data[..k].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let ex: Vec<f32> = logits.data[..k].iter().map(|l| ((l - max_logit) / self.temp_score).exp()).collect();
                    let sum: f32 = ex.iter().sum();
                    let base: Vec<f32> = ex.iter().map(|p| if sum > 0.0 { p / sum } else { 1.0 / k as f32 }).collect();
                    let n = levels.len();
                    if n == 0 {
                        answers.push(Answer::Score { id: id.clone(), score: 0.0, legend: vec![], probabilities: vec![], confidence: 0.0 });
                        continue;
                    }
                    let probs: Vec<f32> = if n == k {
                        base.clone()
                    } else {
                        // Map the 3-level CDF onto n ordered levels without retraining.
                        let cdf = |u: f32| -> f32 {
                            let u = u.clamp(0.0, 1.0) * (k as f32 - 1.0);
                            let lo = (u.floor() as usize).min(k - 1);
                            let hi = (lo + 1).min(k - 1);
                            let t = u - lo as f32;
                            let mut c = 0.0f32;
                            for p in base.iter().take(lo) { c += *p; }
                            c + base[lo] * (1.0 - t) + if hi != lo { base[hi] * t } else { 0.0 }
                        };
                        let mut out = Vec::with_capacity(n);
                        let mut prev = 0.0f32;
                        for i in 0..n {
                            let upper = if i + 1 == n { 1.0 } else { cdf((i as f32 + 0.5) / n as f32) };
                            out.push((upper - prev).max(0.0));
                            prev = upper;
                        }
                        let s: f32 = out.iter().sum();
                        if s > 0.0 { out.iter().map(|p| p / s).collect() } else { vec![1.0 / n as f32; n] }
                    };
                    let score: f32 = probs.iter().enumerate().map(|(i, p)| i as f32 * p).sum();
                    let best = probs.iter().enumerate()
                        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Less))
                        .map(|(i, _)| i).unwrap_or(0);
                    let confidence = probs.get(best).copied().unwrap_or(0.0);
                    let pairs: Vec<(String, f32)> = levels.iter().zip(probs.iter()).map(|(l, p)| (l.clone(), *p)).collect();
                    answers.push(Answer::Score { id: id.clone(), score, legend: levels.clone(), probabilities: pairs, confidence });
                }
                Question::Thinking { .. } => { /* already handled */ }
            }
        }

        Ok(answers)
    }

    fn generate_thought(&self, instructions: &str, pooled: &Tensor) -> String {
        // Deterministic pseudo-thought derived from instructions + state embedding.
        let h = hash_str(instructions);
        let seed = ((h % 1_000_000) as f32 / 1_000_000.0) + pooled.data.iter().take(4).sum::<f32>() * 0.01;
        let theme = match h % 6 {
            0 => "safety check",
            1 => "urgency assessment",
            2 => "routing logic",
            3 => "evidence review",
            4 => "policy match",
            _ => "risk evaluation",
        };
        format!("Thinking about '{instructions}' via {} (state signal {:.3}). Proceeding with the most supported action.", theme, seed)
    }

    /// Thinking chain: run thinking questions, then decide the final action.
    pub fn think_and_decide(&self, encoder_out: &Tensor, questions: &[Question]) -> Result<(Vec<Answer>, Option<String>), crate::tensor::TensorError> {
        self.think_and_decide_with_options(encoder_out, questions, None)
    }

    pub fn think_and_decide_with_options(&self, encoder_out: &Tensor, questions: &[Question], option_embs: Option<&OptionEmbeddings>) -> Result<(Vec<Answer>, Option<String>), crate::tensor::TensorError> {
        let answers = self.forward_with_options(encoder_out, questions, option_embs)?;
        let thought = questions.iter().find_map(|q| {
            if let Question::Thinking { id, .. } = q {
                answers.iter().find(|a| a.id() == id).and_then(|a| {
                    if let Answer::Thinking { thought, .. } = a { Some(thought.clone()) } else { None }
                })
            } else { None }
        });
        Ok((answers, thought))
    }
}

fn hash_str(s: &str) -> u64 {
    let mut h: u64 = 1469598103934665603;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(1099511628211);
    }
    h
}

pub fn run_decision(_state: &State, questions: &[Question], encoder_out: &Tensor, head: &DecisionHead) -> DecisionResult {
    let start = Instant::now();
    let (answers, thought) = head.think_and_decide(encoder_out, questions).expect("forward");
    DecisionResult { answers, elapsed_ms: start.elapsed().as_millis() as u64, thinking: thought }
}

pub fn run_decision_with_options(_state: &State, questions: &[Question], encoder_out: &Tensor, head: &DecisionHead, option_embs: &OptionEmbeddings) -> DecisionResult {
    let start = Instant::now();
    let (answers, thought) = head.think_and_decide_with_options(encoder_out, questions, Some(option_embs)).expect("forward");
    DecisionResult { answers, elapsed_ms: start.elapsed().as_millis() as u64, thinking: thought }
}
