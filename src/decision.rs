//! Decision head + internal thinking chain.
//! Encoder output -> typed answers (noul/choice/score/thinking).
//! Thinking chain: run thinking questions first, feed their trace into action decisions.

use crate::state::{Answer, DecisionResult, Question, State};
use crate::tensor::{Linear, Tensor};
use rand::prelude::*;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct DecisionHead {
    pub thought_proj: Linear,      // thinking hidden -> thought embedding
    pub action_proj: Linear,       // [thought|state] -> action logits
    pub noul_proj: Linear,         // [state] -> noul logit
    pub choice_proj: Linear,       // [state] -> choice logits
    pub score_proj: Linear,        // [state] -> 3 ordered score logits (low/medium/high)
    pub dim: usize,
}

impl DecisionHead {
    pub fn new(dim: usize, num_choices: usize, rng: &mut impl RngCore) -> Self {
        DecisionHead {
            thought_proj: Linear::new(dim, dim, rng),
            action_proj: Linear::new(num_choices, dim, rng),
            noul_proj: Linear::new(1, dim, rng),
            choice_proj: Linear::new(num_choices, dim, rng),
            score_proj: Linear::new(3, dim, rng),
            dim,
        }
    }

    fn mean_pool(x: &Tensor) -> Tensor {
        let seq = x.shape[0];
        let dim = x.shape[1];
        let mut data = vec![0.0f32; dim];
        for i in 0..seq {
            for d in 0..dim {
                data[d] += x.data[i * dim + d];
            }
        }
        for d in 0..dim {
            data[d] /= seq as f32;
        }
        Tensor { shape: vec![dim], data }
    }

    pub fn forward(&self, encoder_out: &Tensor, questions: &[Question]) -> Result<Vec<Answer>, crate::tensor::TensorError> {
        let pooled = Self::mean_pool(encoder_out); // [dim]
        let mut answers = Vec::with_capacity(questions.len());
        let mut thought_trace: Option<String> = None;

        // First pass: thinking questions produce internal trace.
        for q in questions {
            if let Question::Thinking { id, instructions } = q {
                let thought = self.generate_thought(instructions, &pooled);
                thought_trace = Some(format!("[{id}] {instructions}\n{thought}"));
                answers.push(Answer::Thinking { id: id.clone(), thought: thought.clone(), confidence: 0.8 });
            }
        }

        // Second pass: decision questions, conditioned on thought if present.
        let conditioned = if let Some(trace) = &thought_trace {
            // mix thought trace hash into pooled vector as a lightweight bias
            let mut p = pooled.data.clone();
            let h = (hash_trace(trace) % 1_000_000) as f32 / 1_000_000.0 - 0.5;
            for d in 0..p.len() {
                p[d] += h * 0.01;
            }
            Tensor { shape: vec![self.dim], data: p }
        } else {
            pooled.clone()
        };

        for q in questions {
            match q {
                Question::Noul { id, instructions: _, criteria_true: _, criteria_false: _ } => {
                    let logit = self.noul_proj.forward(&conditioned)?.data[0];
                    let noul = 1.0 / (1.0 + (-logit).exp());
                    let confidence = (noul - 0.5).abs() * 2.0;
                    answers.push(Answer::Noul { id: id.clone(), noul, confidence });
                }
                Question::Choice { id, instructions: _, choices } => {
                    let logits = self.choice_proj.forward(&conditioned)?;
                    let n = choices.len().min(logits.data.len());
                    let max_logit = logits.data[..n].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let probs: Vec<f32> = logits.data[..n].iter().map(|l| (l - max_logit).exp()).collect();
                    let sum: f32 = probs.iter().sum();
                    let probs: Vec<f32> = probs.iter().map(|p| if sum > 0.0 { p / sum } else { 1.0 / n as f32 }).collect();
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
                    let ex: Vec<f32> = logits.data[..k].iter().map(|l| (l - max_logit).exp()).collect();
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
        let answers = self.forward(encoder_out, questions)?;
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

fn hash_trace(trace: &str) -> u64 {
    hash_str(trace)
}

pub fn run_decision(_state: &State, questions: &[Question], encoder_out: &Tensor, head: &DecisionHead) -> DecisionResult {
    let start = Instant::now();
    let (answers, thought) = head.think_and_decide(encoder_out, questions).expect("forward");
    DecisionResult { answers, elapsed_ms: start.elapsed().as_millis() as u64, thinking: thought }
}
