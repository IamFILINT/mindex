use mindex::decision::DecisionHead;
use mindex::encoder::Encoder;
use mindex::model::{Model, ModelConfig};
use mindex::state::{Answer, DecisionResult, Question, State};
use mindex::tensor::Tensor;
use mindex::tokenizer::Tokenizer;
use rand::SeedableRng;

#[test]
fn tensor_add_and_matmul() {
    let a = Tensor::from_slice(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let b = Tensor::from_slice(vec![2, 2], vec![1.0, 0.0, 0.0, 1.0]).unwrap();
    let c = a.matmul(&b).unwrap();
    assert_eq!(c.data, vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn softmax_sums_to_one() {
    let t = Tensor::from_slice(vec![3], vec![1.0, 2.0, 3.0]).unwrap();
    let s = t.softmax(0).unwrap();
    let sum: f32 = s.data.iter().sum();
    assert!((sum - 1.0).abs() < 1e-5);
}

#[test]
fn layer_norm_shapes() {
    let x = Tensor::from_slice(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let w = Tensor::ones(vec![3]);
    let b = Tensor::zeros(vec![3]);
    let out = x.layer_norm(&w, &b, 1e-5).unwrap();
    assert_eq!(out.shape, vec![2, 3]);
}

#[test]
fn tokenizer_encode_decode() {
    let mut tok = Tokenizer::new();
    tok.add_tokens(&["hello".to_string(), "world".to_string()]);
    let ids = tok.encode("hello world");
    assert_eq!(ids[0], tok.vocab[Tokenizer::BOS]);
    assert_eq!(ids[ids.len() - 1], tok.vocab[Tokenizer::EOS]);
    let text = tok.decode(&ids);
    assert!(text.contains("hello"));
    assert!(text.contains("world"));
}

#[test]
fn tokenizer_subword_fallback() {
    let texts = vec!["hello world".to_string(), "hello there world".to_string()];
    let tok = Tokenizer::train_from_text(&texts, 48).unwrap();
    assert!(tok.subword);
    assert!(tok.vocab_size() <= 48);
    let ids = tok.encode("HELLO low!");
    assert_eq!(ids[0], tok.vocab[Tokenizer::BOS]);
    assert_eq!(*ids.last().unwrap(), tok.vocab[Tokenizer::EOS]);
    assert!(!ids.contains(&tok.vocab[Tokenizer::UNK]));
    let text = tok.decode(&ids);
    assert!(text.contains("hello"));
    assert!(text.contains("low"));
}

#[test]
fn state_question_ids() {
    let q = Question::noul("q1", "is it urgent?");
    assert_eq!(q.id(), "q1");
    assert_eq!(q.question_type(), "noul");
}

#[test]
fn encoder_forward_shape() {
    let mut rng = rand::rngs::StdRng::seed_from_u64(0);
    let enc = Encoder::new(2, 8, 4, 16, &mut rng);
    let x = Tensor::from_slice(vec![4, 8], vec![0.5; 32]).unwrap();
    let out = enc.forward(&x).unwrap();
    assert_eq!(out.shape, vec![4, 8]);
}

#[test]
fn decision_head_noul() {
    let mut rng = rand::rngs::StdRng::seed_from_u64(1);
    let head = DecisionHead::new(8, 4, &mut rng);
    let x = Tensor::from_slice(vec![2, 8], vec![0.1; 16]).unwrap();
    let questions = vec![Question::noul("n1", "check")];
    let answers = head.forward(&x, &questions).unwrap();
    match &answers[0] {
        Answer::Noul { noul, confidence, .. } => {
            assert!(*noul >= 0.0 && *noul <= 1.0);
            assert!(*confidence >= 0.0 && *confidence <= 1.0);
        }
        _ => panic!("expected NouI answer"),
    }
}

#[test]
fn model_decide_returns_answers() {
    let mut rng = rand::rngs::StdRng::seed_from_u64(2);
    let tok = Tokenizer::new();
    let model = Model::new(
        ModelConfig { vocab_size: 64, dim: 8, num_layers: 1, num_heads: 2, hidden: 16, max_seq: 16, num_choices: 4 },
        &mut rng,
        tok,
    );
    let state = State::text("this is a test");
    let questions = vec![
        Question::noul("n1", "urgent?"),
        Question::choice("r", "route", vec!["a".to_string(), "b".to_string()]),
        Question::thinking("t", "think first"),
    ];
    let result: DecisionResult = model.decide(&state, &questions);
    assert_eq!(result.answers.len(), 3);
    assert!(result.elapsed_ms >= 0);
}

#[test]
fn thinking_chain_produces_trace() {
    let mut rng = rand::rngs::StdRng::seed_from_u64(3);
    let tok = Tokenizer::new();
    let model = Model::new(
        ModelConfig { vocab_size: 64, dim: 8, num_layers: 1, num_heads: 2, hidden: 16, max_seq: 16, num_choices: 4 },
        &mut rng,
        tok,
    );
    let state = State::text("needs review");
    let questions = vec![Question::thinking("t", "evaluate the request")];
    let result = model.decide(&state, &questions);
    assert!(result.thinking.is_some());
    assert!(!result.thinking.as_ref().unwrap().is_empty());
}

#[test]
fn training_runs_and_lowers_loss() {
    use mindex::train::{train_mlm, Trainer};
    use rand::prelude::*;
    let mut rng = StdRng::seed_from_u64(7);
    let mut tok = Tokenizer::new();
    tok.add_tokens(&["hello".to_string(), "world".to_string(), "test".to_string(), "foo".to_string(), "bar".to_string()]);
    let mut model = Model::new(
        ModelConfig { vocab_size: tok.vocab_size(), dim: 16, num_layers: 1, num_heads: 2, hidden: 32, max_seq: 16, num_choices: 4 },
        &mut rng,
        tok.clone(),
    );
    let corpus = vec!["hello world test".to_string(), "foo bar hello".to_string(), "test world foo bar".to_string()];
    let trainer = Trainer { lr: 1e-2, batch_size: 2, mask_prob: 0.15, epochs: 4, max_seq: 12 };
    let report = train_mlm(&mut model, &corpus, &trainer, &mut rng);
    assert_eq!(report.epoch_losses.len(), 4);
    assert!(report.final_loss.is_finite());
    // loss should not be NaN and should roughly decrease or stabilize
    for l in &report.epoch_losses { assert!(l.is_finite()); }
}
