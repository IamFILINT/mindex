//! CPU-friendly tensor math for the thinking-chain decision model.
//! Pure Rust, no SIMD dependency (keeps CI light), f32 tensors.

use serde::{Deserialize, Serialize};
use thiserror::Error;
use rand::Rng;

#[derive(Error, Debug)]
pub enum TensorError {
    #[error("shape mismatch: expected {expected:?}, got {got:?}")]
    ShapeMismatch { expected: Vec<usize>, got: Vec<usize> },
    #[error("index out of bounds: {idx} >= {len}")]
    IndexOutOfBounds { idx: usize, len: usize },
    #[error("cannot broadcast {a:?} with {b:?}")]
    Broadcast { a: Vec<usize>, b: Vec<usize> },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn zeros(shape: Vec<usize>) -> Self {
        let len: usize = shape.iter().product();
        Tensor { shape, data: vec![0.0; len] }
    }

    pub fn ones(shape: Vec<usize>) -> Self {
        let len: usize = shape.iter().product();
        Tensor { shape, data: vec![1.0; len] }
    }

    pub fn random(shape: Vec<usize>, rng: &mut impl rand::RngCore) -> Self {
        let len: usize = shape.iter().product();
        Tensor { shape, data: (0..len).map(|_| rng.gen_range(-0.1..0.1)).collect() }
    }

    pub fn from_slice(shape: Vec<usize>, data: Vec<f32>) -> Result<Self, TensorError> {
        let expected: usize = shape.iter().product();
        if data.len() != expected {
            return Err(TensorError::ShapeMismatch { expected: vec![expected], got: vec![data.len()] });
        }
        Ok(Tensor { shape, data })
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    pub fn idx(&self, indices: &[usize]) -> Result<f32, TensorError> {
        if indices.len() != self.shape.len() {
            return Err(TensorError::ShapeMismatch { expected: self.shape.clone(), got: vec![indices.len()] });
        }
        let mut offset = 0;
        let mut stride = 1;
        for (i, &dim) in self.shape.iter().enumerate().rev() {
            if indices[i] >= dim {
                return Err(TensorError::IndexOutOfBounds { idx: indices[i], len: dim });
            }
            offset += indices[i] * stride;
            stride *= dim;
        }
        Ok(self.data[offset])
    }

    pub fn set(&mut self, indices: &[usize], value: f32) -> Result<(), TensorError> {
        if indices.len() != self.shape.len() {
            return Err(TensorError::ShapeMismatch { expected: self.shape.clone(), got: vec![indices.len()] });
        }
        let mut offset = 0;
        let mut stride = 1;
        for (i, &dim) in self.shape.iter().enumerate().rev() {
            if indices[i] >= dim {
                return Err(TensorError::IndexOutOfBounds { idx: indices[i], len: dim });
            }
            offset += indices[i] * stride;
            stride *= dim;
        }
        self.data[offset] = value;
        Ok(())
    }

    pub fn add(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        if self.shape == other.shape {
            return Ok(Tensor { shape: self.shape.clone(), data: self.data.iter().zip(other.data.iter()).map(|(a, b)| a + b).collect() });
        }
        // last-dim broadcast: self [.., d], other [d]
        if self.rank() >= 1 && other.rank() == 1 && *self.shape.last().unwrap() == other.shape[0] {
            let d = *self.shape.last().unwrap();
            let batch = self.data.len() / d;
            let mut out = Vec::with_capacity(self.data.len());
            for i in 0..self.data.len() {
                out.push(self.data[i] + other.data[i % d]);
            }
            return Ok(Tensor { shape: self.shape.clone(), data: out });
        }
        Err(TensorError::Broadcast { a: self.shape.clone(), b: other.shape.clone() })
    }

    pub fn sub(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        if self.shape == other.shape {
            return Ok(Tensor { shape: self.shape.clone(), data: self.data.iter().zip(other.data.iter()).map(|(a, b)| a - b).collect() });
        }
        if self.rank() >= 1 && other.rank() == 1 && *self.shape.last().unwrap() == other.shape[0] {
            let d = *self.shape.last().unwrap();
            let mut out = Vec::with_capacity(self.data.len());
            for i in 0..self.data.len() {
                out.push(self.data[i] - other.data[i % d]);
            }
            return Ok(Tensor { shape: self.shape.clone(), data: out });
        }
        Err(TensorError::Broadcast { a: self.shape.clone(), b: other.shape.clone() })
    }

    pub fn mul(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        if self.shape == other.shape {
            return Ok(Tensor { shape: self.shape.clone(), data: self.data.iter().zip(other.data.iter()).map(|(a, b)| a * b).collect() });
        }
        if self.rank() >= 1 && other.rank() == 1 && *self.shape.last().unwrap() == other.shape[0] {
            let d = *self.shape.last().unwrap();
            let mut out = Vec::with_capacity(self.data.len());
            for i in 0..self.data.len() {
                out.push(self.data[i] * other.data[i % d]);
            }
            return Ok(Tensor { shape: self.shape.clone(), data: out });
        }
        Err(TensorError::Broadcast { a: self.shape.clone(), b: other.shape.clone() })
    }

    pub fn matmul(&self, other: &Tensor) -> Result<Tensor, TensorError> {
        if self.rank() != 2 || other.rank() != 2 {
            return Err(TensorError::ShapeMismatch { expected: vec![2, 2], got: vec![self.rank(), other.rank()] });
        }
        let m = self.shape[0];
        let k = self.shape[1];
        let k2 = other.shape[0];
        let n = other.shape[1];
        if k != k2 {
            return Err(TensorError::ShapeMismatch { expected: vec![k], got: vec![k2] });
        }
        let mut out = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0;
                for p in 0..k {
                    acc += self.data[i * k + p] * other.data[p * n + j];
                }
                out[i * n + j] = acc;
            }
        }
        Ok(Tensor { shape: vec![m, n], data: out })
    }

    pub fn transpose(&self) -> Result<Tensor, TensorError> {
        if self.rank() != 2 {
            return Err(TensorError::ShapeMismatch { expected: vec![2], got: vec![self.rank()] });
        }
        let m = self.shape[0];
        let n = self.shape[1];
        let mut out = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                out[j * m + i] = self.data[i * n + j];
            }
        }
        Ok(Tensor { shape: vec![n, m], data: out })
    }

    pub fn relu(&self) -> Tensor {
        Tensor { shape: self.shape.clone(), data: self.data.iter().map(|x| x.max(0.0)).collect() }
    }

    pub fn gelu(&self) -> Tensor {
        // Approximate GELU.
        Tensor { shape: self.shape.clone(), data: self.data.iter().map(|x| 0.5 * x * (1.0 + (0.7978845608028654 * (x + 0.044715 * x * x * x)).tanh())).collect() }
    }

    pub fn softmax(&self, dim: usize) -> Result<Tensor, TensorError> {
        if dim >= self.rank() {
            return Err(TensorError::ShapeMismatch { expected: vec![self.rank()], got: vec![dim + 1] });
        }
        let mut out = self.data.clone();
        let outer: usize = self.shape[..dim].iter().product();
        let dim_size = self.shape[dim];
        let inner: usize = self.shape[dim + 1..].iter().product();
        for o in 0..outer {
            for i in 0..inner {
                let base = o * dim_size * inner + i;
                let mut max_val = f32::NEG_INFINITY;
                for d in 0..dim_size {
                    max_val = max_val.max(out[base + d * inner]);
                }
                let mut sum = 0.0;
                for d in 0..dim_size {
                    let v = (out[base + d * inner] - max_val).exp();
                    out[base + d * inner] = v;
                    sum += v;
                }
                for d in 0..dim_size {
                    out[base + d * inner] /= sum;
                }
            }
        }
        Ok(Tensor { shape: self.shape.clone(), data: out })
    }

    pub fn layer_norm(&self, weight: &Tensor, bias: &Tensor, eps: f32) -> Result<Tensor, TensorError> {
        let last = *self.shape.last().unwrap_or(&1);
        if weight.shape != vec![last] || bias.shape != vec![last] {
            return Err(TensorError::ShapeMismatch { expected: vec![last], got: weight.shape.clone() });
        }
        let mut out = vec![0.0f32; self.data.len()];
        let outer: usize = self.data.len() / last;
        for o in 0..outer {
            let base = o * last;
            let mut mean = 0.0;
            for i in 0..last {
                mean += self.data[base + i];
            }
            mean /= last as f32;
            let mut var = 0.0;
            for i in 0..last {
                let d = self.data[base + i] - mean;
                var += d * d;
            }
            var /= last as f32;
            let inv_std = 1.0 / (var + eps).sqrt();
            for i in 0..last {
                out[base + i] = (self.data[base + i] - mean) * inv_std * weight.data[i] + bias.data[i];
            }
        }
        Ok(Tensor { shape: self.shape.clone(), data: out })
    }

    pub fn sigmoid(&self) -> Tensor {
        Tensor { shape: self.shape.clone(), data: self.data.iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect() }
    }

    pub fn sum(&self) -> f32 {
        self.data.iter().sum()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Linear {
    pub weight: Tensor, // [out, in]
    pub bias: Tensor,   // [out]
}

impl Linear {
    pub fn new(out: usize, inp: usize, rng: &mut impl rand::RngCore) -> Self {
        let scale = (1.0 / inp as f32).sqrt();
        let w_data: Vec<f32> = (0..out * inp).map(|_| rng.gen_range(-scale..scale)).collect();
        let b_data: Vec<f32> = vec![0.0; out];
        Linear {
            weight: Tensor { shape: vec![out, inp], data: w_data },
            bias: Tensor { shape: vec![out], data: b_data },
        }
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor, TensorError> {
        // x: [..., in] ; weight: [out, in] => [..., out]
        let in_dim = *self.weight.shape.last().unwrap_or(&1);
        let x_rank = x.rank();
        if x.shape[x_rank - 1] != in_dim {
            return Err(TensorError::ShapeMismatch { expected: vec![in_dim], got: vec![x.shape[x_rank - 1]] });
        }
        let batch: usize = x.data.len() / in_dim;
        let x2 = Tensor { shape: vec![batch, in_dim], data: x.data.clone() };
        let out = x2.matmul(&self.weight.transpose()?)?;
        out.add(&self.bias)
    }
}

pub struct Embedding {
    pub weight: Tensor, // [vocab, dim]
}

impl Embedding {
    pub fn new(vocab: usize, dim: usize, rng: &mut impl rand::RngCore) -> Self {
        Embedding { weight: Tensor::random(vec![vocab, dim], rng) }
    }

    pub fn forward(&self, ids: &[usize]) -> Tensor {
        let dim = self.weight.shape[1];
        let mut data = Vec::with_capacity(ids.len() * dim);
        for &id in ids {
            let id = id.min(self.weight.shape[0] - 1);
            let base = id * dim;
            for d in 0..dim {
                data.push(self.weight.data[base + d]);
            }
        }
        Tensor { shape: vec![ids.len(), dim], data }
    }
}
