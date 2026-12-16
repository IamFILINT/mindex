//! Transformer encoder core (CPU-only).
//! Small, stack of identical encoder layers producing contextual embeddings.

use crate::tensor::{Linear, Tensor};
use rand::prelude::*;

#[derive(Debug, Clone)]
pub struct Attention {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub out_proj: Linear,
    pub head_dim: usize,
    pub num_heads: usize,
}

impl Attention {
    pub fn new(dim: usize, num_heads: usize, rng: &mut impl RngCore) -> Self {
        assert!(dim % num_heads == 0);
        let head_dim = dim / num_heads;
        Attention {
            q_proj: Linear::new(dim, dim, rng),
            k_proj: Linear::new(dim, dim, rng),
            v_proj: Linear::new(dim, dim, rng),
            out_proj: Linear::new(dim, dim, rng),
            head_dim,
            num_heads,
        }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor, crate::tensor::TensorError> {
        let q = self.q_proj.forward(x)?;
        let k = self.k_proj.forward(x)?;
        let v = self.v_proj.forward(x)?;
        // x: [seq, dim]
        let seq = x.shape[0];
        let dim = x.shape[1];
        let head_dim = self.head_dim;
        let num_heads = self.num_heads;
        // reshape q/k/v to [seq, num_heads, head_dim]
        // scores: [num_heads, seq, seq]
        let mut scores = vec![vec![vec![0.0f32; seq]; seq]; num_heads];
        for h in 0..num_heads {
            for i in 0..seq {
                for j in 0..seq {
                    let mut acc = 0.0;
                    for d in 0..head_dim {
                        let qv = q.data[i * dim + h * head_dim + d];
                        let kv = k.data[j * dim + h * head_dim + d];
                        acc += qv * kv;
                    }
                    scores[h][i][j] = acc / (head_dim as f32).sqrt();
                }
            }
        }
        // softmax over last dim per head
        let mut attn = vec![vec![vec![0.0f32; seq]; seq]; num_heads];
        for h in 0..num_heads {
            for i in 0..seq {
                let row = &scores[h][i];
                let max_val = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0;
                for j in 0..seq {
                    let v = (row[j] - max_val).exp();
                    attn[h][i][j] = v;
                    sum += v;
                }
                for j in 0..seq {
                    attn[h][i][j] /= sum;
                }
            }
        }
        // context: [seq, dim] = attn @ v reshaped
        let mut out_data = vec![0.0f32; seq * dim];
        for i in 0..seq {
            for d in 0..dim {
                let h = d / head_dim;
                let hd = d % head_dim;
                let mut acc = 0.0;
                for j in 0..seq {
                    acc += attn[h][i][j] * v.data[j * dim + h * head_dim + hd];
                }
                out_data[i * dim + d] = acc;
            }
        }
        let context = Tensor { shape: vec![seq, dim], data: out_data };
        self.out_proj.forward(&context)
    }
}

#[derive(Debug, Clone)]
pub struct FeedForward {
    pub w1: Linear,
    pub w2: Linear,
}

impl FeedForward {
    pub fn new(dim: usize, hidden: usize, rng: &mut impl RngCore) -> Self {
        FeedForward { w1: Linear::new(hidden, dim, rng), w2: Linear::new(dim, hidden, rng) }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor, crate::tensor::TensorError> {
        let h = self.w1.forward(x)?.relu();
        self.w2.forward(&h)
    }
}

#[derive(Debug, Clone)]
pub struct LayerNorm {
    pub weight: Tensor,
    pub bias: Tensor,
    pub eps: f32,
}

impl LayerNorm {
    pub fn new(dim: usize) -> Self {
        LayerNorm { weight: Tensor::ones(vec![dim]), bias: Tensor::zeros(vec![dim]), eps: 1e-5 }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor, crate::tensor::TensorError> {
        x.layer_norm(&self.weight, &self.bias, self.eps)
    }
}

#[derive(Debug, Clone)]
pub struct EncoderLayer {
    pub attention: Attention,
    pub feed_forward: FeedForward,
    pub ln1: LayerNorm,
    pub ln2: LayerNorm,
}

impl EncoderLayer {
    pub fn new(dim: usize, num_heads: usize, hidden: usize, rng: &mut impl RngCore) -> Self {
        EncoderLayer {
            attention: Attention::new(dim, num_heads, rng),
            feed_forward: FeedForward::new(dim, hidden, rng),
            ln1: LayerNorm::new(dim),
            ln2: LayerNorm::new(dim),
        }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor, crate::tensor::TensorError> {
        let attn_out = self.attention.forward(x)?;
        let residual1 = x.add(&attn_out)?;
        let norm1 = self.ln1.forward(&residual1)?;
        let ff_out = self.feed_forward.forward(&norm1)?;
        let residual2 = norm1.add(&ff_out)?;
        self.ln2.forward(&residual2)
    }
}

#[derive(Debug, Clone)]
pub struct Encoder {
    pub layers: Vec<EncoderLayer>,
}

impl Encoder {
    pub fn new(num_layers: usize, dim: usize, num_heads: usize, hidden: usize, rng: &mut impl RngCore) -> Self {
        let layers = (0..num_layers).map(|_| EncoderLayer::new(dim, num_heads, hidden, rng)).collect();
        Encoder { layers }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor, crate::tensor::TensorError> {
        let mut out = x.clone();
        for layer in &self.layers {
            out = layer.forward(&out)?;
        }
        Ok(out)
    }
}
