//! Training: MLM (mask + predict tokens) with reverse-mode backprop,
//! Adam optimizer, and a synthetic-corpus generator (teacher distillation).

use crate::model::Model;
use crate::state::{Entry, Question, State};
use crate::tokenizer::Tokenizer;
use rand::prelude::*;
use std::path::Path;

// Supervised-training settings. These add no model weights.
const SUPERVISED_DROPOUT: f32 = 0.1;
const PROTO_TAU: f32 = 0.2;
const PROTO_WEIGHT: f32 = 0.2;
const WEIGHT_DECAY: f32 = 0.01;

/// Learning-rate schedule: short warm-up, then cosine decay to 5% of base LR.
fn scheduled_lr(base_lr: f32, step: usize, total_steps: usize, warmup_steps: usize) -> f32 {
    if total_steps == 0 { return base_lr; }
    let step = step.max(1).min(total_steps);
    if step <= warmup_steps {
        return base_lr * step as f32 / warmup_steps.max(1) as f32;
    }
    let span = (total_steps - warmup_steps).max(1) as f32;
    let progress = ((step - warmup_steps) as f32 / span).min(1.0);
    let cosine = 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
    base_lr * (0.05 + 0.95 * cosine)
}

pub struct Trainer {
    pub lr: f32,
    pub batch_size: usize,
    pub mask_prob: f32,
    pub epochs: usize,
    pub max_seq: usize,
}

impl Default for Trainer {
    fn default() -> Self {
        Trainer { lr: 1e-3, batch_size: 8, mask_prob: 0.15, epochs: 5, max_seq: 32 }
    }
}

pub struct TrainReport {
    pub epoch_losses: Vec<f32>,
    pub final_loss: f32,
}

// ===========================================================================
// Teacher corpus (distilled knowledge)
// ===========================================================================

pub fn default_corpus() -> Vec<String> {
    const CORPUS: &[&str] = &[
        "production is down and the site is returning 500 errors for every user",
        "payment processing has completely stopped customers cannot pay",
        "database is unreachable the whole application is offline",
        "users are locked out and cannot log in at all right now",
        "the checkout page is broken and we are losing revenue every minute",
        "api latency has spiked to 30 seconds and requests are timing out",
        "memory usage keeps growing until the server crashes every few hours",
        "all deployments are failing the build is red and nothing ships",
        "security incident unauthorized access to the customer database",
        "the site is fully unavailable and customers are complaining loudly",
        "the export button sometimes does not download the report",
        "search results are slow but they eventually return correct data",
        "the mobile layout is misaligned on small phones",
        "emails are delayed by about an hour but they still arrive",
        "password reset link expires too quickly for the customer to use",
        "the dashboard shows stale numbers until the user refreshes",
        "some users see a blank profile picture randomly",
        "the printer dialog hangs and needs to be cancelled manually",
        "error messages are shown in english instead of the local language",
        "billing invoice totals are slightly off by a few cents",
        "the beta feature flag does not apply to some accounts",
        "the footer copyright year still says 2021",
        "colour contrast on the secondary button could be improved",
        "the favicon is missing in some browsers",
        "text in the newsletter template has a small typo",
        "icons are slightly misaligned on high dpi screens",
        "the loading spinner jitter is a little choppy",
        "documentation links point to the old help center",
        "tooltip text wraps awkwardly on narrow screens",
        "the office will be closed on friday for maintenance",
        "our team meeting is scheduled for tuesday morning as usual",
        "please review the attached quarterly report before next week",
        "we welcome the new engineers joining the platform team",
        "the package arrived safely at the reception desk",
        "coffee and snacks are available in the kitchen area",
        "photos from the conference are now in the shared album",
        "thanks everyone for joining the workshop this afternoon",
        "happy holidays to the entire distributed team",
        "the new parking policy starts on the first of next month",
        "the training session recorded for remote participants",
        "lunch is provided for attendees during the full day event",
        "the meeting notes and action items were published to the wiki",
        "we updated the team photo on the about page",
        "books donated to the office library sorted by topic",
        "the reception desk moved to the ground floor near the entrance",
        "plant watering duty rotates between the floor volunteers",
        "seating plan changed to open the collaboration corner",
    ];
    CORPUS.iter().map(|s| s.to_string()).collect()
}

pub fn default_decisions() -> (Vec<State>, Vec<Question>) {
    let states = vec![
        State { entry: Entry::text("production is down and the site is returning 500 errors for every user") },
        State { entry: Entry::text("payment processing has completely stopped customers cannot pay") },
        State { entry: Entry::text("the mobile layout is misaligned on small phones") },
        State { entry: Entry::text("the footer copyright year still says 2021") },
        State { entry: Entry::text("the office will be closed on friday for maintenance") },
        State { entry: Entry::text("search results are slow but they eventually return correct data") },
        State { entry: Entry::text("security incident unauthorized access to the customer database") },
        State { entry: Entry::text("please review the attached quarterly report before next week") },
    ];
    let questions = vec![
        Question::noul("urgent", "Does this require immediate human escalation?"),
        Question::choice("team", "Which team should own this?", vec!["engineering".into(), "billing".into(), "facilities".into(), "other".into()]),
        Question::score("priority", "How urgent is this issue?", vec!["low".into(), "medium".into(), "high".into()]),
    ];
    (states, questions)
}

pub fn save_corpus<P: AsRef<Path>>(dir: P) -> std::io::Result<()> {
    let dir = dir.as_ref();
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("teacher_corpus.txt"), default_corpus().join("\n"))?;
    Ok(())
}

// ===========================================================================
// Flat-tensor helpers
// ===========================================================================

fn relu(x: &[f32]) -> Vec<f32> { x.iter().map(|v| v.max(0.0)).collect() }

fn layernorm_fwd(x: &[f32], batch: usize, dim: usize, weight: &[f32], bias: &[f32], eps: f32) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut out = vec![0.0f32; batch * dim];
    let mut means = vec![0.0f32; batch];
    let mut invs = vec![0.0f32; batch];
    for b in 0..batch {
        let xb = &x[b * dim..(b + 1) * dim];
        let mean: f32 = xb.iter().sum::<f32>() / dim as f32;
        let var: f32 = xb.iter().map(|v| { let d = v - mean; d * d }).sum::<f32>() / dim as f32;
        let inv_std = 1.0 / (var + eps).sqrt();
        means[b] = mean; invs[b] = inv_std;
        let ob = &mut out[b * dim..];
        for i in 0..dim { ob[i] = (xb[i] - mean) * inv_std * weight[i] + bias[i]; }
    }
    (out, means, invs)
}

fn layernorm_bwd(dout: &[f32], x: &[f32], batch: usize, dim: usize, mean: &[f32], inv_std: &[f32],
                 weight: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut dx = vec![0.0f32; batch * dim];
    let mut dw = vec![0.0f32; dim];
    let mut db = vec![0.0f32; dim];
    for b in 0..batch {
        let xb = &x[b * dim..];
        let db_row = &dout[b * dim..];
        let dxb = &mut dx[b * dim..];
        let m = mean[b]; let is = inv_std[b];
        let mut sum_dy = 0.0f32;
        let mut sum_dy_xn = 0.0f32;
        for i in 0..dim {
            let xn = (xb[i] - m) * is;
            sum_dy += db_row[i] * weight[i];
            sum_dy_xn += db_row[i] * weight[i] * xn;
        }
        for i in 0..dim {
            let xn = (xb[i] - m) * is;
            let term1 = db_row[i] * weight[i];
            let term2 = xn * sum_dy_xn / (dim as f32);
            let term3 = sum_dy / (dim as f32);
            dxb[i] = is * (term1 - term2 - term3);
            dw[i] += db_row[i] * xn;
            db[i] += db_row[i];
        }
    }
    (dx, dw, db)
}

fn softmax_rows(logits: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let lg = &logits[r * cols..];
        let ob = &mut out[r * cols..];
        let mx = lg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0.0f32;
        for c in 0..cols { let v = (lg[c] - mx).exp(); ob[c] = v; s += v; }
        for c in 0..cols { ob[c] /= s; }
    }
    out
}

pub fn linear_fwd(x: &[f32], batch: usize, inp: usize, w: &[f32], out_dim: usize, bias: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; batch * out_dim];
    for b in 0..batch {
        let xb = &x[b * inp..];
        let ob = &mut out[b * out_dim..];
        for j in 0..out_dim {
            let mut acc = bias[j];
            let wj = &w[j * inp..];
            for p in 0..inp { acc += xb[p] * wj[p]; }
            ob[j] = acc;
        }
    }
    out
}

// backward linear: returns (dx[b,i], dw[j,i], db[j])
fn linear_bwd(dout: &[f32], x: &[f32], batch: usize, inp: usize, out_dim: usize, w: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut dx = vec![0.0f32; batch * inp];
    let mut dw = vec![0.0f32; out_dim * inp];
    let mut db = vec![0.0f32; out_dim];
    for b in 0..batch {
        let db_row = &dout[b * out_dim..];
        let xb = &x[b * inp..];
        let dxb = &mut dx[b * inp..];
        for j in 0..out_dim {
            let d = db_row[j];
            db[j] += d;
            let wj = &w[j * inp..];
            for p in 0..inp {
                dw[j * inp + p] += d * xb[p];
                dxb[p] += d * wj[p];
            }
        }
    }
    (dx, dw, db)
}

fn add_into(dst: &mut [f32], src: &[f32]) {
    for (a, b) in dst.iter_mut().zip(src.iter()) { *a += b; }
}

// ===========================================================================
// Forward pass with full cache
// ===========================================================================

struct LayerCache {
    x: Vec<f32>,              // layer input [seq, dim]
    q: Vec<f32>, k: Vec<f32>, v: Vec<f32>,   // [seq, dim]
    residual1: Vec<f32>,      // [seq, dim]
    ln1_out: Vec<f32>,        // [seq, dim]
    ln1_mean: Vec<f32>, ln1_inv: Vec<f32>,
    hidden: Vec<f32>,         // [seq, hidden]
    residual2: Vec<f32>,      // [seq, dim]
    ln2_mean: Vec<f32>, ln2_inv: Vec<f32>,
    attn_probs: Vec<f32>,     // [num_heads, seq, seq]
    attn_ctx: Vec<f32>,       // [seq, dim]
}

fn model_forward(model: &Model, ids: &[usize]) -> (Vec<f32>, Vec<LayerCache>) {
    let dim = model.config.dim;
    let seq = ids.len();
    let num_heads = model.config.num_heads;
    let head_dim = dim / num_heads;
    let hidden = model.config.hidden;

    let mut h = vec![0.0f32; seq * dim];
    for i in 0..seq {
        let src = &model.embedding.weight.data[ids[i] * dim..];
        let pos = &model.pos_embedding.data[i * dim..];
        let eb = &mut h[i * dim..];
        for d in 0..dim { eb[d] = src[d] + pos[d]; }
    }

    let mut caches = Vec::with_capacity(model.encoder.layers.len());
    for layer in &model.encoder.layers {
        let x = h.clone();

        let q = linear_fwd(&x, seq, dim, &layer.attention.q_proj.weight.data, dim, &layer.attention.q_proj.bias.data);
        let k = linear_fwd(&x, seq, dim, &layer.attention.k_proj.weight.data, dim, &layer.attention.k_proj.bias.data);
        let v = linear_fwd(&x, seq, dim, &layer.attention.v_proj.weight.data, dim, &layer.attention.v_proj.bias.data);

        let mut scores = vec![0.0f32; num_heads * seq * seq];
        for hh in 0..num_heads {
            for i in 0..seq {
                for j in 0..seq {
                    let mut acc = 0.0f32;
                    for d in 0..head_dim {
                        acc += q[i * dim + hh * head_dim + d] * k[j * dim + hh * head_dim + d];
                    }
                    scores[hh * seq * seq + i * seq + j] = acc / (head_dim as f32).sqrt();
                }
            }
        }
        let probs = softmax_rows(&scores, num_heads * seq, seq);

        let mut ctx = vec![0.0f32; seq * dim];
        for hh in 0..num_heads {
            for i in 0..seq {
                for d in 0..head_dim {
                    let mut acc = 0.0f32;
                    for j in 0..seq {
                        acc += probs[hh * seq * seq + i * seq + j] * v[j * dim + hh * head_dim + d];
                    }
                    ctx[i * dim + hh * head_dim + d] = acc;
                }
            }
        }

        let attn_proj = linear_fwd(&ctx, seq, dim, &layer.attention.out_proj.weight.data, dim, &layer.attention.out_proj.bias.data);

        let mut r1 = vec![0.0f32; seq * dim];
        for i in 0..(seq * dim) { r1[i] = x[i] + attn_proj[i]; }

        let (ln1o, lm1, li1) = layernorm_fwd(&r1, seq, dim, &layer.ln1.weight.data, &layer.ln1.bias.data, 1e-5);

        let w1o = linear_fwd(&ln1o, seq, dim, &layer.feed_forward.w1.weight.data, hidden, &layer.feed_forward.w1.bias.data);
        let hidden_out = relu(&w1o);

        let out2 = linear_fwd(&hidden_out, seq, hidden, &layer.feed_forward.w2.weight.data, dim, &layer.feed_forward.w2.bias.data);

        let mut r2 = vec![0.0f32; seq * dim];
        for i in 0..(seq * dim) { r2[i] = ln1o[i] + out2[i]; }

        let (ln2o, lm2, li2) = layernorm_fwd(&r2, seq, dim, &layer.ln2.weight.data, &layer.ln2.bias.data, 1e-5);

        h = ln2o.clone();
        caches.push(LayerCache { x, q, k, v, residual1: r1, ln1_out: ln1o,
            ln1_mean: lm1, ln1_inv: li1, hidden: hidden_out, residual2: r2,
            ln2_mean: lm2, ln2_inv: li2, attn_probs: probs, attn_ctx: ctx });
    }

    (h, caches)
}

// ===========================================================================
// MLM training step
// ===========================================================================

pub fn train_mlm(model: &mut Model, corpus: &[String], trainer: &Trainer, rng: &mut impl RngCore) -> TrainReport {
    let seqs: Vec<Vec<usize>> = corpus.iter()
        .map(|l| model.tok.encode(l))
        .map(|ids| ids.iter().take(trainer.max_seq).copied().collect())
        .filter(|ids: &Vec<usize>| ids.len() >= 3)
        .collect();
    if seqs.is_empty() {
        return TrainReport { epoch_losses: vec![], final_loss: f32::NAN };
    }

    let n_params = param_count(model);
    let mut m = vec![0.0f32; n_params];
    let mut v = vec![0.0f32; n_params];
    let mut t = 0usize;
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let mut epoch_losses = Vec::new();

    let mut flat = vec![0.0f32; n_params];
    let offs = flat_offsets(model);

    for _ in 0..trainer.epochs {
        let mut shuffled = seqs.clone();
        shuffled.shuffle(rng);
        let mut loss_sum = 0.0f64;
        let mut count = 0usize;

        for batch in shuffled.chunks(trainer.batch_size) {
            flat.iter_mut().for_each(|x| *x = 0.0);
            let mut batch_loss = 0.0f32;
            for ids in batch {
                let (loss, g) = mlm_single(model, ids, trainer.mask_prob, rng, &offs);
                batch_loss += loss;
                add_into(&mut flat, &g);
            }
            batch_loss /= batch.len() as f32;
            if !batch_loss.is_finite() { continue; }
            loss_sum += batch_loss as f64;
            count += 1;
            // Average the gradients over the batch and clip the global norm.
            let inv = 1.0 / batch.len() as f32;
            for x in flat.iter_mut() { *x *= inv; }
            let norm = flat.iter().map(|x| x * x).sum::<f32>().sqrt();
            if !norm.is_finite() { continue; }
            if norm > 1.0 {
                for x in flat.iter_mut() { *x /= norm; }
            }
            t += 1;
            adam_apply(model, &flat, &mut m, &mut v, t, trainer.lr, b1, b2, eps);
        }
        epoch_losses.push((loss_sum / count.max(1) as f64) as f32);
    }

    TrainReport { final_loss: *epoch_losses.last().unwrap_or(&f32::NAN), epoch_losses }
}

fn param_count(model: &Model) -> usize {
    let dim = model.config.dim;
    let mut n = model.config.vocab_size * dim + model.config.max_seq * dim;
    for l in &model.encoder.layers {
        n += l.attention.q_proj.weight.len() + l.attention.q_proj.bias.len();
        n += l.attention.k_proj.weight.len() + l.attention.k_proj.bias.len();
        n += l.attention.v_proj.weight.len() + l.attention.v_proj.bias.len();
        n += l.attention.out_proj.weight.len() + l.attention.out_proj.bias.len();
        n += l.feed_forward.w1.weight.len() + l.feed_forward.w1.bias.len();
        n += l.feed_forward.w2.weight.len() + l.feed_forward.w2.bias.len();
        n += l.ln1.weight.len() + l.ln1.bias.len();
        n += l.ln2.weight.len() + l.ln2.bias.len();
    }
    n += model.mlm_head.weight.len() + model.mlm_head.bias.len();
    n
}

fn flat_offsets(model: &Model) -> Vec<(usize, usize)> {
    let dim = model.config.dim;
    let mut offs = Vec::new();
    let mut cur = 0usize;
    let push_range = |offs: &mut Vec<(usize, usize)>, cur: &mut usize, len: usize| {
        offs.push((*cur, *cur + len));
        *cur += len;
    };
    push_range(&mut offs, &mut cur, model.config.vocab_size * dim);        // embedding
    push_range(&mut offs, &mut cur, model.config.max_seq * dim);          // pos
    for l in &model.encoder.layers {
        for lw in [&l.attention.q_proj, &l.attention.k_proj, &l.attention.v_proj, &l.attention.out_proj] {
            push_range(&mut offs, &mut cur, lw.weight.len() + lw.bias.len());
        }
        for lw in [&l.feed_forward.w1, &l.feed_forward.w2] {
            push_range(&mut offs, &mut cur, lw.weight.len() + lw.bias.len());
        }
        push_range(&mut offs, &mut cur, l.ln1.weight.len() + l.ln1.bias.len());
        push_range(&mut offs, &mut cur, l.ln2.weight.len() + l.ln2.bias.len());
    }
    push_range(&mut offs, &mut cur, model.mlm_head.weight.len() + model.mlm_head.bias.len());
    offs
}

fn mlm_single(model: &Model, ids: &[usize], mask_prob: f32, rng: &mut impl RngCore, offs: &[(usize, usize)]) -> (f32, Vec<f32>) {
    let dim = model.config.dim;
    let seq = ids.len();
    let vocab = model.config.vocab_size;
    let num_heads = model.config.num_heads;
    let head_dim = dim / num_heads;
    let hidden = model.config.hidden;

    let mut mask = vec![false; seq];
    for i in 1..seq - 1 { if rng.gen::<f32>() < mask_prob { mask[i] = true; } }
    if !mask.iter().any(|&x| x) { mask[seq / 2] = true; }

    let masked_ids: Vec<usize> = ids.iter().enumerate().map(|(i, &id)| {
        if mask[i] { model.tok.vocab.get(Tokenizer::MASK).copied().unwrap_or(id) } else { id }
    }).collect();

    let (h, caches) = model_forward(model, &masked_ids);

    let logits = linear_fwd(&h, seq, dim, &model.mlm_head.weight.data, vocab, &model.mlm_head.bias.data);

    let mut dlogits = vec![0.0f32; seq * vocab];
    let mut loss_sum = 0.0f32;
    let mut n_masked = 0usize;
    for i in 0..seq {
        if !mask[i] { continue; }
        let t = ids[i];
        let lg = &logits[i * vocab..];
        let mx = lg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0.0f32;
        for c in 0..vocab { s += (lg[c] - mx).exp(); }
        let lse = mx + s.ln();
        loss_sum += lse - lg[t];
        n_masked += 1;
        let dl = &mut dlogits[i * vocab..];
        for c in 0..vocab {
            let p = (lg[c] - mx).exp() / s;
            dl[c] = p - if c == t { 1.0 } else { 0.0 };
        }
    }
    let nm = n_masked.max(1) as f32;
    let loss = loss_sum / nm;
    if n_masked > 0 {
        for v in dlogits.iter_mut() { *v /= nm; }
    }

    let total: usize = offs.iter().map(|(_, s)| *s).sum();
    let mut g = vec![0.0f32; total];

    // mlm head grads
    let (m_off, _) = *offs.last().unwrap();
    let mlm_base = m_off;
    let w_len = model.mlm_head.weight.len();
    for i in 0..seq {
        if !mask[i] { continue; }
        let dl = &dlogits[i * vocab..];
        let hi = &h[i * dim..];
        for j in 0..vocab {
            let d = dl[j];
            for p in 0..dim { g[mlm_base + j * dim + p] += d * hi[p]; }
            g[mlm_base + w_len + j] += d;
        }
    }

    // dh [seq, dim]
    let mut dh = vec![0.0f32; seq * dim];
    for i in 0..seq {
        if !mask[i] { continue; }
        let dl = &dlogits[i * vocab..];
        let dh_row = &mut dh[i * dim..];
        for j in 0..vocab {
            let d = dl[j];
            let wj = &model.mlm_head.weight.data[j * dim..];
            for p in 0..dim { dh_row[p] += d * wj[p]; }
        }
    }

    // backward through encoder layers in reverse
    let mut grad_h = dh;
    for (li, layer) in model.encoder.layers.iter().enumerate().rev() {
        let c = &caches[li];
        let base = 2 + li * 8;

        // ln2 backward -> (d_r2, dw_ln2, db_ln2)
        let ln2_off = offs[base + 7];
        let (d_r2, dw_ln2, db_ln2) = layernorm_bwd(&grad_h, &c.residual2, seq, dim, &c.ln2_mean, &c.ln2_inv, &layer.ln2.weight.data);
        add_into(&mut g[ln2_off.0..ln2_off.0 + layer.ln2.weight.len()], &dw_ln2);
        add_into(&mut g[ln2_off.0 + layer.ln2.weight.len()..ln2_off.1], &db_ln2);

        // r2 = ln1o + out2  => d_ln1o = d_r2 ; dout2 = d_r2
        let mut d_ln1o = d_r2.clone();
        let dout2 = &d_r2;

        // out2 = hidden @ W2^T + b2
        let w2_off = offs[base + 5];
        let (d_hidden, dw_w2, db_w2) = linear_bwd(dout2, &c.hidden, seq, hidden, dim, &layer.feed_forward.w2.weight.data);
        add_into(&mut g[w2_off.0..w2_off.0 + layer.feed_forward.w2.weight.len()], &dw_w2);
        add_into(&mut g[w2_off.0 + layer.feed_forward.w2.weight.len()..w2_off.1], &db_w2);

        // hidden = relu(w1o)
        let dw1o: Vec<f32> = d_hidden.iter().zip(c.hidden.iter()).map(|(d, hh)| d * if *hh > 0.0 { 1.0 } else { 0.0 }).collect();
        let w1_off = offs[base + 4];
        let (d_ln1o_ff, dw_w1, db_w1) = linear_bwd(&dw1o, &c.ln1_out, seq, dim, hidden, &layer.feed_forward.w1.weight.data);
        add_into(&mut g[w1_off.0..w1_off.0 + layer.feed_forward.w1.weight.len()], &dw_w1);
        add_into(&mut g[w1_off.0 + layer.feed_forward.w1.weight.len()..w1_off.1], &db_w1);

        for i in 0..d_ln1o.len() { d_ln1o[i] += d_ln1o_ff[i]; }

        // ln1 backward -> (d_r1, dw_ln1, db_ln1)
        let ln1_off = offs[base + 6];
        let (d_r1, dw_ln1, db_ln1) = layernorm_bwd(&d_ln1o, &c.residual1, seq, dim, &c.ln1_mean, &c.ln1_inv, &layer.ln1.weight.data);
        add_into(&mut g[ln1_off.0..ln1_off.0 + layer.ln1.weight.len()], &dw_ln1);
        add_into(&mut g[ln1_off.0 + layer.ln1.weight.len()..ln1_off.1], &db_ln1);

        // r1 = x + attn_out => d_x = d_r1 ; d_attn_out = d_r1
        let mut d_x = d_r1.clone();
        let d_attn_out = &d_r1;

        // attn_out = ctx @ Wo^T + bo
        let outp_off = offs[base + 3];
        let (d_ctx, dw_o, db_o) = linear_bwd(d_attn_out, &c.attn_ctx, seq, dim, dim, &layer.attention.out_proj.weight.data);
        add_into(&mut g[outp_off.0..outp_off.0 + layer.attention.out_proj.weight.len()], &dw_o);
        add_into(&mut g[outp_off.0 + layer.attention.out_proj.weight.len()..outp_off.1], &db_o);

        // ctx[i,h,d] = sum_j probs[h][i][j]*v[j,h,d]
        let mut d_probs = vec![0.0f32; num_heads * seq * seq];
        let mut d_v = vec![0.0f32; seq * dim];
        for hh in 0..num_heads {
            for i in 0..seq {
                for j in 0..seq {
                    let mut acc = 0.0f32;
                    for d in 0..head_dim {
                        acc += d_ctx[i * dim + hh * head_dim + d] * c.v[j * dim + hh * head_dim + d];
                    }
                    d_probs[hh * seq * seq + i * seq + j] = acc;
                    let dvj = &mut d_v[j * dim + hh * head_dim..];
                    for d in 0..head_dim { dvj[d] += c.attn_probs[hh * seq * seq + i * seq + j] * d_ctx[i * dim + hh * head_dim + d]; }
                }
            }
        }
        // v grads + dx from v branch
        let v_off = offs[base + 2];
        let (dxv, dw_v, db_v) = linear_bwd(&d_v, &c.x, seq, dim, dim, &layer.attention.v_proj.weight.data);
        add_into(&mut g[v_off.0..v_off.0 + layer.attention.v_proj.weight.len()], &dw_v);
        add_into(&mut g[v_off.0 + layer.attention.v_proj.weight.len()..v_off.1], &db_v);

        // softmax backward: d_scores = probs * (d_probs - sum(d_probs*probs))
        let mut d_scores = vec![0.0f32; num_heads * seq * seq];
        for hh in 0..num_heads {
            for i in 0..seq {
                let mut dot = 0.0f32;
                for j in 0..seq { dot += d_probs[hh * seq * seq + i * seq + j] * c.attn_probs[hh * seq * seq + i * seq + j]; }
                for j in 0..seq {
                    d_scores[hh * seq * seq + i * seq + j] = c.attn_probs[hh * seq * seq + i * seq + j] *
                        (d_probs[hh * seq * seq + i * seq + j] - dot);
                }
            }
        }

        let mut d_q = vec![0.0f32; seq * dim];
        let mut d_k = vec![0.0f32; seq * dim];
        let scale = 1.0 / (head_dim as f32).sqrt();
        for hh in 0..num_heads {
            for i in 0..seq {
                for d in 0..head_dim {
                    let mut accq = 0.0f32;
                    for j in 0..seq {
                        let ds = d_scores[hh * seq * seq + i * seq + j] * scale;
                        accq += ds * c.k[j * dim + hh * head_dim + d];
                        d_k[j * dim + hh * head_dim + d] += ds * c.q[i * dim + hh * head_dim + d];
                    }
                    d_q[i * dim + hh * head_dim + d] = accq;
                }
            }
        }

        let q_off = offs[base + 0];
        let k_off = offs[base + 1];
        let (dxq, dw_q, db_q) = linear_bwd(&d_q, &c.x, seq, dim, dim, &layer.attention.q_proj.weight.data);
        add_into(&mut g[q_off.0..q_off.0 + layer.attention.q_proj.weight.len()], &dw_q);
        add_into(&mut g[q_off.0 + layer.attention.q_proj.weight.len()..q_off.1], &db_q);
        let (dxk, dw_k, db_k) = linear_bwd(&d_k, &c.x, seq, dim, dim, &layer.attention.k_proj.weight.data);
        add_into(&mut g[k_off.0..k_off.0 + layer.attention.k_proj.weight.len()], &dw_k);
        add_into(&mut g[k_off.0 + layer.attention.k_proj.weight.len()..k_off.1], &db_k);

        for i in 0..d_x.len() {
            d_x[i] += dxq[i] + dxk[i] + dxv[i];
        }

        grad_h = d_x;
    }

    // embedding + positional grads from grad_h (grad wrt emb+pos input)
    let emb_off = offs[0];
    let pos_off = offs[1];
    for i in 0..seq {
        for d in 0..dim {
            g[emb_off.0 + masked_ids[i] * dim + d] += grad_h[i * dim + d];
            g[pos_off.0 + i * dim + d] += grad_h[i * dim + d];
        }
    }

    (loss, g)
}

fn adam_apply(model: &mut Model, grads: &[f32], m: &mut [f32], v: &mut [f32], t: usize, lr: f32, b1: f32, b2: f32, eps: f32) {
    let lr_t = lr * (1.0 - b2.powi(t as i32)).sqrt() / (1.0 - b1.powi(t as i32));
    let mut idx = 0usize;
    let mut apply = |g: &mut [f32], mm: &mut [f32], vv: &mut [f32]| {
        for i in 0..g.len() {
            let gr = grads[idx]; idx += 1;
            mm[i] = b1 * mm[i] + (1.0 - b1) * gr;
            vv[i] = b2 * vv[i] + (1.0 - b2) * gr * gr;
            if !gr.is_finite() { continue; }
            let mh = mm[i] / (1.0 - b1.powi(t as i32));
            let vh = vv[i] / (1.0 - b2.powi(t as i32));
            let updated = g[i] - lr_t * mh / (vh.sqrt() + eps);
            if updated.is_finite() { g[i] = updated; }
        }
    };

    let emb_len = model.embedding.weight.data.len();
    let pos_len = model.pos_embedding.data.len();
    apply(&mut model.embedding.weight.data, &mut m[..emb_len], &mut v[..emb_len]);
    let mut off = emb_len;
    apply(&mut model.pos_embedding.data, &mut m[off..off + pos_len], &mut v[off..off + pos_len]);
    off += pos_len;

    for layer in &mut model.encoder.layers {
        for lw in [&mut layer.attention.q_proj, &mut layer.attention.k_proj, &mut layer.attention.v_proj, &mut layer.attention.out_proj] {
            let wl = lw.weight.data.len();
            let bl = lw.bias.data.len();
            apply(&mut lw.weight.data, &mut m[off..off + wl], &mut v[off..off + wl]);
            off += wl;
            apply(&mut lw.bias.data, &mut m[off..off + bl], &mut v[off..off + bl]);
            off += bl;
        }
        for lw in [&mut layer.feed_forward.w1, &mut layer.feed_forward.w2] {
            let wl = lw.weight.data.len();
            let bl = lw.bias.data.len();
            apply(&mut lw.weight.data, &mut m[off..off + wl], &mut v[off..off + wl]);
            off += wl;
            apply(&mut lw.bias.data, &mut m[off..off + bl], &mut v[off..off + bl]);
            off += bl;
        }
        let ln1_wl = layer.ln1.weight.data.len();
        let ln1_bl = layer.ln1.bias.data.len();
        apply(&mut layer.ln1.weight.data, &mut m[off..off + ln1_wl], &mut v[off..off + ln1_wl]);
        off += ln1_wl;
        apply(&mut layer.ln1.bias.data, &mut m[off..off + ln1_bl], &mut v[off..off + ln1_bl]);
        off += ln1_bl;
        let ln2_wl = layer.ln2.weight.data.len();
        let ln2_bl = layer.ln2.bias.data.len();
        apply(&mut layer.ln2.weight.data, &mut m[off..off + ln2_wl], &mut v[off..off + ln2_wl]);
        off += ln2_wl;
        apply(&mut layer.ln2.bias.data, &mut m[off..off + ln2_bl], &mut v[off..off + ln2_bl]);
        off += ln2_bl;
    }
    let mlm_wl = model.mlm_head.weight.data.len();
    let mlm_bl = model.mlm_head.bias.data.len();
    apply(&mut model.mlm_head.weight.data, &mut m[off..off + mlm_wl], &mut v[off..off + mlm_wl]);
    off += mlm_wl;
    apply(&mut model.mlm_head.bias.data, &mut m[off..off + mlm_bl], &mut v[off..off + mlm_bl]);
}

// ===========================================================================
// Supervised fine-tuning: encoder + route choice head
// ===========================================================================

pub struct SupervisedReport {
    pub epoch_losses: Vec<f32>,
    pub final_loss: f32,
}

fn supervised_offsets(model: &Model) -> Vec<(usize, usize)> {
    let dim = model.config.dim;
    let mut offs = Vec::new();
    let mut cur = 0usize;
    let push_range = |offs: &mut Vec<(usize, usize)>, cur: &mut usize, len: usize| {
        offs.push((*cur, *cur + len));
        *cur += len;
    };
    push_range(&mut offs, &mut cur, model.config.vocab_size * dim);
    push_range(&mut offs, &mut cur, model.config.max_seq * dim);
    for l in &model.encoder.layers {
        for lw in [&l.attention.q_proj, &l.attention.k_proj, &l.attention.v_proj, &l.attention.out_proj] {
            push_range(&mut offs, &mut cur, lw.weight.len() + lw.bias.len());
        }
        for lw in [&l.feed_forward.w1, &l.feed_forward.w2] {
            push_range(&mut offs, &mut cur, lw.weight.len() + lw.bias.len());
        }
        push_range(&mut offs, &mut cur, l.ln1.weight.len() + l.ln1.bias.len());
        push_range(&mut offs, &mut cur, l.ln2.weight.len() + l.ln2.bias.len());
    }
    push_range(&mut offs, &mut cur, model.head.choice_proj.weight.len() + model.head.choice_proj.bias.len());
    push_range(&mut offs, &mut cur, model.head.noul_proj.weight.len() + model.head.noul_proj.bias.len());
    push_range(&mut offs, &mut cur, model.head.score_proj.weight.len() + model.head.score_proj.bias.len());
    push_range(&mut offs, &mut cur, model.head.query_proj.weight.len() + model.head.query_proj.bias.len());
    push_range(&mut offs, &mut cur, model.head.pool_proj.weight.len() + model.head.pool_proj.bias.len());
    offs
}

fn supervised_single(model: &Model, ids: &[usize], target: usize, target_noul: f32, target_score: usize, offs: &[(usize, usize)], option_embs: &[Vec<f32>], option_hats: &[Vec<f32>], route_weight: f32, dropout: f32, rng: &mut impl RngCore) -> (f32, Vec<f32>) {
    let dim = model.config.dim;
    let seq = ids.len();
    let num_heads = model.config.num_heads;
    let head_dim = dim / num_heads;
    let hidden = model.config.hidden;
    let nc = model.config.num_choices;
    let total = offs.last().map(|r| r.1).unwrap_or(0);

    let (h, caches) = model_forward(model, ids);

    // Attention pooling: weight each token by a learned gate score.
    let gate_w = &model.head.pool_proj.weight.data;
    let gate_b = model.head.pool_proj.bias.data[0];
    let mut gate_scores = vec![0.0f32; seq];
    for i in 0..seq {
        let mut acc = gate_b;
        for d in 0..dim { acc += gate_w[d] * h[i * dim + d]; }
        gate_scores[i] = acc;
    }
    let gmax = gate_scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut attn = vec![0.0f32; seq];
    let mut asum = 0.0f32;
    for i in 0..seq { attn[i] = (gate_scores[i] - gmax).exp(); asum += attn[i]; }
    for i in 0..seq { attn[i] /= asum; }
    let mut pooled = vec![0.0f32; dim];
    for i in 0..seq {
        for d in 0..dim { pooled[d] += attn[i] * h[i * dim + d]; }
    }

    // Dropout on the pooled state for regularization. No new weights.
    let mut drop_mask = vec![1.0f32; dim];
    if dropout > 0.0 {
        let keep = 1.0 - dropout;
        for d in 0..dim {
            if rng.gen::<f32>() < dropout {
                drop_mask[d] = 0.0;
                pooled[d] = 0.0;
            } else {
                drop_mask[d] = 1.0 / keep;
                pooled[d] *= drop_mask[d];
            }
        }
    }

    // Query vector for option-text matching.
    let mut q = vec![0.0f32; dim];
    for j in 0..dim {
        let mut acc = model.head.query_proj.bias.data[j];
        let row = &model.head.query_proj.weight.data[j * dim..(j + 1) * dim];
        for d in 0..dim { acc += row[d] * pooled[d]; }
        q[j] = acc;
    }
    let inv_sqrt_dim = 1.0 / (dim.max(1) as f32).sqrt();
    let mut logits = vec![0.0f32; nc];
    for c in 0..nc {
        let mut acc = model.head.choice_proj.bias.data[c];
        let wc = &model.head.choice_proj.weight.data[c * dim..c * dim + dim];
        for d in 0..dim { acc += pooled[d] * wc[d]; }
        if let Some(e) = option_embs.get(c) {
            let ex: f32 = q.iter().zip(e.iter()).map(|(a, b)| a * b).sum();
            acc += ex * inv_sqrt_dim;
        }
        logits[c] = acc;
    }
    let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut ex = vec![0.0f32; nc];
    let mut s = 0.0f32;
    for c in 0..nc { ex[c] = (logits[c] - mx).exp(); s += ex[c]; }
    let mut probs = vec![0.0f32; nc];
    for c in 0..nc { probs[c] = ex[c] / s; }
    // Label smoothing keeps predicted probabilities calibrated.
    let smooth = 0.05f32;
    let route_target = |c: usize| (1.0 - smooth) * if c == target { 1.0 } else { 0.0 } + smooth / nc as f32;
    let route_loss: f32 = route_weight * (0..nc).map(|c| -route_target(c) * probs[c].max(1e-9).ln()).sum::<f32>();
    let mut dlogits = probs;
    for c in 0..nc { dlogits[c] = route_weight * (dlogits[c] - route_target(c)); }

    // Escalation (needs_human) head.
    let noul_w = &model.head.noul_proj.weight.data[..dim];
    let mut noul_logit = model.head.noul_proj.bias.data[0];
    for d in 0..dim { noul_logit += pooled[d] * noul_w[d]; }
    let noul_pred = 1.0 / (1.0 + (-noul_logit).exp());
    // No label smoothing for needs_human: it is very unbalanced.
    let noul_target = target_noul.clamp(0.0, 1.0);
    let noul_loss = -(noul_target * noul_pred.max(1e-9).ln() + (1.0 - noul_target) * (1.0 - noul_pred).max(1e-9).ln());
    let dnoul = noul_pred - noul_target;

    // Priority score head: 3 ordered classes (low, medium, high).
    let nscore = 3usize;
    let mut score_logits = vec![0.0f32; nscore];
    for c in 0..nscore {
        score_logits[c] = model.head.score_proj.bias.data[c];
        let wc = &model.head.score_proj.weight.data[c * dim..(c + 1) * dim];
        for d in 0..dim { score_logits[c] += pooled[d] * wc[d]; }
    }
    let smx = score_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut score_probs = vec![0.0f32; nscore];
    let mut ssum = 0.0f32;
    for c in 0..nscore { score_probs[c] = (score_logits[c] - smx).exp(); ssum += score_probs[c]; }
    for c in 0..nscore { score_probs[c] /= ssum; }
    let sidx = target_score.min(nscore - 1);
    let score_target = |c: usize| (1.0 - smooth) * if c == sidx { 1.0 } else { 0.0 } + smooth / nscore as f32;
    let score_loss: f32 = (0..nscore).map(|c| -score_target(c) * score_probs[c].max(1e-9).ln()).sum();
    let dscore: Vec<f32> = (0..nscore).map(|c| score_probs[c] - score_target(c)).collect();

    // Push-pull alignment: pull the pooled state toward its route-text embedding
    // and push it away from all other route-text embeddings. No new weights.
    let mut proto_loss = 0.0f32;
    let mut d_proto_pooled = vec![0.0f32; dim];
    if option_hats.len() >= nc {
        let p_norm = pooled.iter().map(|x| x * x).sum::<f32>().sqrt();
        if p_norm > 1e-6 {
            let p_hat: Vec<f32> = pooled.iter().map(|x| x / p_norm).collect();
            let inv_tau = 1.0 / PROTO_TAU;
            let mut sim = vec![0.0f32; nc];
            for c in 0..nc {
                let s: f32 = p_hat.iter().zip(option_hats[c].iter()).map(|(a, b)| a * b).sum();
                sim[c] = s * inv_tau;
            }
            let sm = sim.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut pprobs = vec![0.0f32; nc];
            let mut psum = 0.0f32;
            for c in 0..nc { pprobs[c] = (sim[c] - sm).exp(); psum += pprobs[c]; }
            for c in 0..nc { pprobs[c] /= psum; }
            proto_loss = (0..nc).map(|c| -route_target(c) * pprobs[c].max(1e-9).ln()).sum();
            let mut d_p_hat = vec![0.0f32; dim];
            for c in 0..nc {
                let ds = (pprobs[c] - route_target(c)) * inv_tau * PROTO_WEIGHT * route_weight;
                for d in 0..dim { d_p_hat[d] += ds * option_hats[c][d]; }
            }
            let dot: f32 = p_hat.iter().zip(d_p_hat.iter()).map(|(a, b)| a * b).sum();
            for d in 0..dim {
                d_proto_pooled[d] = (d_p_hat[d] - p_hat[d] * dot) / p_norm;
            }
        }
    }

    let loss = route_loss + noul_loss + score_loss + PROTO_WEIGHT * route_weight * proto_loss;
    if !loss.is_finite() || dlogits.iter().any(|x| !x.is_finite()) || !dnoul.is_finite() || dscore.iter().any(|x| !x.is_finite()) {
        return (0.0, vec![0.0; total]);
    }

    let mut g = vec![0.0f32; total];
    let head_base = offs.len() - 5;
    let choice_off = offs[head_base];
    let noul_off = offs[head_base + 1];
    let score_off = offs[head_base + 2];
    let query_off = offs[head_base + 3];

    // choice head gradients
    let w_len = model.head.choice_proj.weight.len();
    for c in 0..nc {
        let dl = dlogits[c];
        for d in 0..dim { g[choice_off.0 + c * dim + d] += dl * pooled[d]; }
        g[choice_off.0 + w_len + c] += dl;
    }
    let mut d_pooled = vec![0.0f32; dim];
    for c in 0..nc {
        let dl = dlogits[c];
        let wc = &model.head.choice_proj.weight.data[c * dim..c * dim + dim];
        for d in 0..dim { d_pooled[d] += dl * wc[d]; }
    }
    // option-text query residual gradients
    let mut dq = vec![0.0f32; dim];
    for c in 0..nc {
        let g_c = dlogits[c];
        if let Some(e) = option_embs.get(c) {
            let ge = g_c * inv_sqrt_dim;
            for j in 0..dim { dq[j] += ge * e[j]; }
        }
    }
    let query_w_len = model.head.query_proj.weight.len();
    for j in 0..dim {
        let dj = dq[j];
        for d in 0..dim {
            g[query_off.0 + j * dim + d] += dj * pooled[d];
            d_pooled[d] += dj * model.head.query_proj.weight.data[j * dim + d];
        }
        g[query_off.0 + query_w_len + j] += dj;
    }
    // noul head gradients
    let noul_w_len = model.head.noul_proj.weight.len();
    for d in 0..dim {
        g[noul_off.0 + d] += dnoul * pooled[d];
        d_pooled[d] += dnoul * noul_w[d];
    }
    g[noul_off.0 + noul_w_len] += dnoul;
    // priority score head gradients
    let score_w_len = model.head.score_proj.weight.len();
    for c in 0..nscore {
        let ds = dscore[c];
        let wc = &model.head.score_proj.weight.data[c * dim..(c + 1) * dim];
        for d in 0..dim {
            g[score_off.0 + c * dim + d] += ds * pooled[d];
            d_pooled[d] += ds * wc[d];
        }
        g[score_off.0 + score_w_len + c] += ds;
    }
    for d in 0..dim { d_pooled[d] += d_proto_pooled[d]; }

    // Backprop through dropout and attention pooling.
    let mut d_raw = vec![0.0f32; dim];
    for d in 0..dim { d_raw[d] = d_pooled[d] * drop_mask[d]; }
    let mut token_dot = vec![0.0f32; seq];
    for i in 0..seq {
        let mut acc = 0.0f32;
        for d in 0..dim { acc += h[i * dim + d] * d_raw[d]; }
        token_dot[i] = acc;
    }
    let mut expected_dot = 0.0f32;
    for i in 0..seq { expected_dot += attn[i] * token_dot[i]; }
    let mut d_gate_scores = vec![0.0f32; seq];
    for i in 0..seq { d_gate_scores[i] = attn[i] * (token_dot[i] - expected_dot); }
    let mut grad_h = vec![0.0f32; seq * dim];
    for i in 0..seq {
        let ds = d_gate_scores[i];
        for d in 0..dim {
            grad_h[i * dim + d] = attn[i] * d_raw[d] + ds * gate_w[d];
        }
    }
    // Gradient for the attention gate.
    let pool_off = offs[offs.len() - 1];
    for d in 0..dim {
        let mut acc = 0.0f32;
        for i in 0..seq { acc += d_gate_scores[i] * h[i * dim + d]; }
        g[pool_off.0 + d] += acc;
    }
    let mut gate_b_grad = 0.0f32;
    for i in 0..seq { gate_b_grad += d_gate_scores[i]; }
    g[pool_off.0 + dim] += gate_b_grad;

    // backward through encoder layers
    for (li, layer) in model.encoder.layers.iter().enumerate().rev() {
        let c = &caches[li];
        let base = 2 + li * 8;

        let ln2_off = offs[base + 7];
        let (d_r2, dw_ln2, db_ln2) = layernorm_bwd(&grad_h, &c.residual2, seq, dim, &c.ln2_mean, &c.ln2_inv, &layer.ln2.weight.data);
        add_into(&mut g[ln2_off.0..ln2_off.0 + layer.ln2.weight.len()], &dw_ln2);
        add_into(&mut g[ln2_off.0 + layer.ln2.weight.len()..ln2_off.1], &db_ln2);

        let mut d_ln1o = d_r2.clone();
        let dout2 = &d_r2;

        let w2_off = offs[base + 5];
        let (d_hidden, dw_w2, db_w2) = linear_bwd(dout2, &c.hidden, seq, hidden, dim, &layer.feed_forward.w2.weight.data);
        add_into(&mut g[w2_off.0..w2_off.0 + layer.feed_forward.w2.weight.len()], &dw_w2);
        add_into(&mut g[w2_off.0 + layer.feed_forward.w2.weight.len()..w2_off.1], &db_w2);

        let dw1o: Vec<f32> = d_hidden.iter().zip(c.hidden.iter()).map(|(d, hh)| d * if *hh > 0.0 { 1.0 } else { 0.0 }).collect();
        let w1_off = offs[base + 4];
        let (d_ln1o_ff, dw_w1, db_w1) = linear_bwd(&dw1o, &c.ln1_out, seq, dim, hidden, &layer.feed_forward.w1.weight.data);
        add_into(&mut g[w1_off.0..w1_off.0 + layer.feed_forward.w1.weight.len()], &dw_w1);
        add_into(&mut g[w1_off.0 + layer.feed_forward.w1.weight.len()..w1_off.1], &db_w1);

        for i in 0..d_ln1o.len() { d_ln1o[i] += d_ln1o_ff[i]; }

        let ln1_off = offs[base + 6];
        let (d_r1, dw_ln1, db_ln1) = layernorm_bwd(&d_ln1o, &c.residual1, seq, dim, &c.ln1_mean, &c.ln1_inv, &layer.ln1.weight.data);
        add_into(&mut g[ln1_off.0..ln1_off.0 + layer.ln1.weight.len()], &dw_ln1);
        add_into(&mut g[ln1_off.0 + layer.ln1.weight.len()..ln1_off.1], &db_ln1);

        let mut d_x = d_r1.clone();
        let d_attn_out = &d_r1;

        let outp_off = offs[base + 3];
        let (d_ctx, dw_o, db_o) = linear_bwd(d_attn_out, &c.attn_ctx, seq, dim, dim, &layer.attention.out_proj.weight.data);
        add_into(&mut g[outp_off.0..outp_off.0 + layer.attention.out_proj.weight.len()], &dw_o);
        add_into(&mut g[outp_off.0 + layer.attention.out_proj.weight.len()..outp_off.1], &db_o);

        let mut d_probs = vec![0.0f32; num_heads * seq * seq];
        let mut d_v = vec![0.0f32; seq * dim];
        for hh in 0..num_heads {
            for i in 0..seq {
                for j in 0..seq {
                    let mut acc = 0.0f32;
                    for d in 0..head_dim {
                        acc += d_ctx[i * dim + hh * head_dim + d] * c.v[j * dim + hh * head_dim + d];
                    }
                    d_probs[hh * seq * seq + i * seq + j] = acc;
                    let dvj = &mut d_v[j * dim + hh * head_dim..];
                    for d in 0..head_dim { dvj[d] += c.attn_probs[hh * seq * seq + i * seq + j] * d_ctx[i * dim + hh * head_dim + d]; }
                }
            }
        }
        let v_off = offs[base + 2];
        let (dxv, dw_v, db_v) = linear_bwd(&d_v, &c.x, seq, dim, dim, &layer.attention.v_proj.weight.data);
        add_into(&mut g[v_off.0..v_off.0 + layer.attention.v_proj.weight.len()], &dw_v);
        add_into(&mut g[v_off.0 + layer.attention.v_proj.weight.len()..v_off.1], &db_v);

        let mut d_scores = vec![0.0f32; num_heads * seq * seq];
        for hh in 0..num_heads {
            for i in 0..seq {
                let mut dot = 0.0f32;
                for j in 0..seq { dot += d_probs[hh * seq * seq + i * seq + j] * c.attn_probs[hh * seq * seq + i * seq + j]; }
                for j in 0..seq {
                    d_scores[hh * seq * seq + i * seq + j] = c.attn_probs[hh * seq * seq + i * seq + j] *
                        (d_probs[hh * seq * seq + i * seq + j] - dot);
                }
            }
        }

        let mut d_q = vec![0.0f32; seq * dim];
        let mut d_k = vec![0.0f32; seq * dim];
        let scale = 1.0 / (head_dim as f32).sqrt();
        for hh in 0..num_heads {
            for i in 0..seq {
                for d in 0..head_dim {
                    let mut accq = 0.0f32;
                    for j in 0..seq {
                        let ds = d_scores[hh * seq * seq + i * seq + j] * scale;
                        accq += ds * c.k[j * dim + hh * head_dim + d];
                        d_k[j * dim + hh * head_dim + d] += ds * c.q[i * dim + hh * head_dim + d];
                    }
                    d_q[i * dim + hh * head_dim + d] = accq;
                }
            }
        }

        let q_off = offs[base + 0];
        let k_off = offs[base + 1];
        let (dxq, dw_q, db_q) = linear_bwd(&d_q, &c.x, seq, dim, dim, &layer.attention.q_proj.weight.data);
        add_into(&mut g[q_off.0..q_off.0 + layer.attention.q_proj.weight.len()], &dw_q);
        add_into(&mut g[q_off.0 + layer.attention.q_proj.weight.len()..q_off.1], &db_q);
        let (dxk, dw_k, db_k) = linear_bwd(&d_k, &c.x, seq, dim, dim, &layer.attention.k_proj.weight.data);
        add_into(&mut g[k_off.0..k_off.0 + layer.attention.k_proj.weight.len()], &dw_k);
        add_into(&mut g[k_off.0 + layer.attention.k_proj.weight.len()..k_off.1], &db_k);

        for i in 0..d_x.len() { d_x[i] += dxq[i] + dxk[i] + dxv[i]; }
        grad_h = d_x;
    }

    let emb_off = offs[0];
    let pos_off = offs[1];
    for i in 0..seq {
        for d in 0..dim {
            g[emb_off.0 + ids[i] * dim + d] += grad_h[i * dim + d];
            g[pos_off.0 + i * dim + d] += grad_h[i * dim + d];
        }
    }

    (loss, g)
}

fn adam_apply_supervised(model: &mut Model, grads: &[f32], m: &mut [f32], v: &mut [f32], t: usize, lr: f32, b1: f32, b2: f32, eps: f32) {
    let lr_t = lr * (1.0 - b2.powi(t as i32)).sqrt() / (1.0 - b1.powi(t as i32));
    let mut idx = 0usize;
    let mut apply = |g: &mut [f32], mm: &mut [f32], vv: &mut [f32], decay: bool| {
        for i in 0..g.len() {
            let gr = grads[idx]; idx += 1;
            mm[i] = b1 * mm[i] + (1.0 - b1) * gr;
            vv[i] = b2 * vv[i] + (1.0 - b2) * gr * gr;
            if !gr.is_finite() { continue; }
            let mh = mm[i] / (1.0 - b1.powi(t as i32));
            let vh = vv[i] / (1.0 - b2.powi(t as i32));
            let mut updated = g[i] - lr_t * mh / (vh.sqrt() + eps);
            if decay { updated -= lr_t * WEIGHT_DECAY * g[i]; }
            if updated.is_finite() { g[i] = updated; }
        }
    };

    let emb_len = model.embedding.weight.data.len();
    let pos_len = model.pos_embedding.data.len();
    apply(&mut model.embedding.weight.data, &mut m[..emb_len], &mut v[..emb_len], true);
    let mut off = emb_len;
    apply(&mut model.pos_embedding.data, &mut m[off..off + pos_len], &mut v[off..off + pos_len], true);
    off += pos_len;

    for layer in &mut model.encoder.layers {
        for lw in [&mut layer.attention.q_proj, &mut layer.attention.k_proj, &mut layer.attention.v_proj, &mut layer.attention.out_proj] {
            let wl = lw.weight.data.len();
            let bl = lw.bias.data.len();
            apply(&mut lw.weight.data, &mut m[off..off + wl], &mut v[off..off + wl], true);
            off += wl;
            apply(&mut lw.bias.data, &mut m[off..off + bl], &mut v[off..off + bl], false);
            off += bl;
        }
        for lw in [&mut layer.feed_forward.w1, &mut layer.feed_forward.w2] {
            let wl = lw.weight.data.len();
            let bl = lw.bias.data.len();
            apply(&mut lw.weight.data, &mut m[off..off + wl], &mut v[off..off + wl], true);
            off += wl;
            apply(&mut lw.bias.data, &mut m[off..off + bl], &mut v[off..off + bl], false);
            off += bl;
        }
        let ln1_wl = layer.ln1.weight.data.len();
        let ln1_bl = layer.ln1.bias.data.len();
        apply(&mut layer.ln1.weight.data, &mut m[off..off + ln1_wl], &mut v[off..off + ln1_wl], false);
        off += ln1_wl;
        apply(&mut layer.ln1.bias.data, &mut m[off..off + ln1_bl], &mut v[off..off + ln1_bl], false);
        off += ln1_bl;
        let ln2_wl = layer.ln2.weight.data.len();
        let ln2_bl = layer.ln2.bias.data.len();
        apply(&mut layer.ln2.weight.data, &mut m[off..off + ln2_wl], &mut v[off..off + ln2_wl], false);
        off += ln2_wl;
        apply(&mut layer.ln2.bias.data, &mut m[off..off + ln2_bl], &mut v[off..off + ln2_bl], false);
        off += ln2_bl;
    }
    let head_wl = model.head.choice_proj.weight.data.len();
    let head_bl = model.head.choice_proj.bias.data.len();
    apply(&mut model.head.choice_proj.weight.data, &mut m[off..off + head_wl], &mut v[off..off + head_wl], true);
    off += head_wl;
    apply(&mut model.head.choice_proj.bias.data, &mut m[off..off + head_bl], &mut v[off..off + head_bl], false);
    off += head_bl;
    let noul_wl = model.head.noul_proj.weight.data.len();
    let noul_bl = model.head.noul_proj.bias.data.len();
    apply(&mut model.head.noul_proj.weight.data, &mut m[off..off + noul_wl], &mut v[off..off + noul_wl], true);
    off += noul_wl;
    apply(&mut model.head.noul_proj.bias.data, &mut m[off..off + noul_bl], &mut v[off..off + noul_bl], false);
    off += noul_bl;
    let score_wl = model.head.score_proj.weight.data.len();
    let score_bl = model.head.score_proj.bias.data.len();
    apply(&mut model.head.score_proj.weight.data, &mut m[off..off + score_wl], &mut v[off..off + score_wl], true);
    off += score_wl;
    apply(&mut model.head.score_proj.bias.data, &mut m[off..off + score_bl], &mut v[off..off + score_bl], false);
    off += score_bl;
    let query_wl = model.head.query_proj.weight.data.len();
    let query_bl = model.head.query_proj.bias.data.len();
    apply(&mut model.head.query_proj.weight.data, &mut m[off..off + query_wl], &mut v[off..off + query_wl], true);
    off += query_wl;
    apply(&mut model.head.query_proj.bias.data, &mut m[off..off + query_bl], &mut v[off..off + query_bl], false);
    off += query_bl;
    let pool_wl = model.head.pool_proj.weight.data.len();
    let pool_bl = model.head.pool_proj.bias.data.len();
    apply(&mut model.head.pool_proj.weight.data, &mut m[off..off + pool_wl], &mut v[off..off + pool_wl], true);
    off += pool_wl;
    apply(&mut model.head.pool_proj.bias.data, &mut m[off..off + pool_bl], &mut v[off..off + pool_bl], false);
    let _ = off;
}

/// Fine-tune encoder and decision heads on labeled examples (full backprop).
pub fn train_supervised(model: &mut Model, examples: &[crate::model::LabeledExample], lr: f32, epochs: usize, batch_size: usize, rng: &mut impl RngCore) -> SupervisedReport {
    use rand::seq::SliceRandom;
    let mut routes: Vec<String> = examples.iter().map(|e| e.route.clone()).collect();
    routes.sort();
    routes.dedup();
    let route_to_idx: std::collections::HashMap<String, usize> = routes.iter().enumerate().map(|(i, r)| (r.clone(), i)).collect();
    model.ensure_choice_capacity(routes.len());
    let seqs: Vec<(Vec<usize>, usize, f32, usize)> = examples.iter().filter_map(|e| {
        let ids: Vec<usize> = model.tok.encode(&e.text).into_iter().take(model.config.max_seq).collect();
        if ids.len() < 2 { return None; }
        let target = *route_to_idx.get(&e.route)?;
        let priority_idx: usize = match e.priority.as_str() {
            "low" => 0,
            "high" => 2,
            _ => 1,
        };
        Some((ids, target, e.needs_human.clamp(0.0, 1.0), priority_idx))
    }).collect();
    if seqs.is_empty() {
        return SupervisedReport { epoch_losses: vec![], final_loss: f32::NAN };
    }
    let route_option_texts: Vec<String> = routes.iter()
        .map(|r| r.replace('_', " ").to_lowercase())
        .collect();
    let offs = supervised_offsets(model);
    let n_params = offs.last().map(|r| r.1).unwrap_or(0);
    let mut m = vec![0.0f32; n_params];
    let mut v = vec![0.0f32; n_params];
    let mut t = 0usize;
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let mut flat = vec![0.0f32; n_params];
    let mut epoch_losses = Vec::new();

    // Route weights: routes with more rows get less weight (inverse sqrt frequency).
    let mut route_counts = vec![0usize; routes.len()];
    for (_, target, _, _) in &seqs { route_counts[*target] += 1; }
    let mean_count = seqs.len() as f32 / routes.len().max(1) as f32;
    let mut route_weights: Vec<f32> = route_counts.iter()
        .map(|&c| (mean_count / c.max(1) as f32).sqrt())
        .collect();
    let mean_weight = seqs.iter().map(|(_, target, _, _)| route_weights[*target]).sum::<f32>()
        / seqs.len() as f32;
    if mean_weight > 0.0 {
        for w in route_weights.iter_mut() { *w /= mean_weight; }
    }

    let batches_per_epoch = (seqs.len() + batch_size.max(1) - 1) / batch_size.max(1);
    let total_steps = batches_per_epoch * epochs;
    let warmup_steps = (total_steps / 10).max(1);

    for _ in 0..epochs {
        // Refresh option-text embeddings from the current encoder once per epoch.
        let option_embs: Vec<Vec<f32>> = route_option_texts.iter().map(|t| model.encode_pooled(t)).collect();
        let option_hats: Vec<Vec<f32>> = option_embs.iter().map(|e| {
            let n = e.iter().map(|x| x * x).sum::<f32>().sqrt();
            if n > 1e-6 { e.iter().map(|x| x / n).collect() } else { vec![0.0; e.len()] }
        }).collect();
        let mut order: Vec<usize> = (0..seqs.len()).collect();
        order.shuffle(rng);
        let mut loss_sum = 0.0f64;
        let mut count = 0usize;
        for batch in order.chunks(batch_size.max(1)) {
            flat.iter_mut().for_each(|x| *x = 0.0);
            let mut batch_loss = 0.0f32;
            for &idx in batch {
                let (ids, target, target_noul, target_score) = &seqs[idx];
                let (loss, g) = supervised_single(
                    model, ids, *target, *target_noul, *target_score, &offs,
                    &option_embs, &option_hats, route_weights[*target], SUPERVISED_DROPOUT, &mut *rng,
                );
                batch_loss += loss;
                add_into(&mut flat, &g);
            }
            batch_loss /= batch.len() as f32;
            if !batch_loss.is_finite() { continue; }
            loss_sum += batch_loss as f64;
            count += 1;
            let inv = 1.0 / batch.len() as f32;
            for x in flat.iter_mut() { *x *= inv; }
            let norm = flat.iter().map(|x| x * x).sum::<f32>().sqrt();
            if !norm.is_finite() { continue; }
            if norm > 1.0 {
                for x in flat.iter_mut() { *x /= norm; }
            }
            t += 1;
            let step_lr = scheduled_lr(lr, t, total_steps, warmup_steps);
            adam_apply_supervised(model, &flat, &mut m, &mut v, t, step_lr, b1, b2, eps);
        }
        epoch_losses.push((loss_sum / count.max(1) as f64) as f32);
    }
    SupervisedReport { final_loss: *epoch_losses.last().unwrap_or(&f32::NAN), epoch_losses }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Model, ModelConfig};
    use rand::rngs::StdRng;

    #[test]
    fn tensor_forward_matches_training_forward() {
        let mut rng = StdRng::seed_from_u64(0);
        let tok = Tokenizer::new();
        let cfg = ModelConfig {
            vocab_size: tok.vocab_size(),
            dim: 8,
            num_layers: 2,
            num_heads: 2,
            hidden: 16,
            max_seq: 16,
            num_choices: 4,
        };
        let model = Model::new(cfg, &mut rng, tok);
        let ids = model.tok.encode("hello world test");
        let tensor_out = model.forward(&ids).expect("tensor forward");
        let (flat_out, _) = model_forward(&model, &ids);
        assert_eq!(tensor_out.data.len(), flat_out.len());
        let mut max_diff = 0.0f32;
        for (a, b) in tensor_out.data.iter().zip(flat_out.iter()) {
            max_diff = max_diff.max((a - b).abs());
        }
        eprintln!("max diff between tensor and flat forward: {}", max_diff);
        assert!(max_diff < 1e-4, "forward paths differ: {}", max_diff);
    }
}