//! CLI for mindex: train from your own data, then run decisions.

use clap::{Parser, Subcommand};
use mindex::model::{Model, ModelConfig};
use mindex::pieces::PieceSet;
use mindex::state::{Answer, Question, State};
use mindex::tokenizer::Tokenizer;
use mindex::Runtime;
use rand::prelude::*;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(name = "mindex")]
#[command(about = "Modular AI runtime: decision model with thinking chain, file-based pieces, CPU-only.")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Train tokenizer + init model pieces from your own text files.
    Train {
        /// Folder containing .txt training files
        #[arg(short, long, default_value = "data")]
        data: PathBuf,
        /// Output directory for saved pieces
        #[arg(short, long, default_value = "pieces")]
        out: PathBuf,
        /// Max vocab size
        #[arg(long, default_value = "2048")]
        max_vocab: usize,
        /// Model dimension
        #[arg(long, default_value = "128")]
        dim: usize,
        /// Number of encoder layers
        #[arg(long, default_value = "2")]
        layers: usize,
        /// Number of attention heads
        #[arg(long, default_value = "4")]
        heads: usize,
        /// MLM training epochs
        #[arg(long, default_value = "10")]
        epochs: usize,
    },
    /// Run a decision over a state with typed questions.
    Decide {
        /// Pieces directory
        #[arg(short, long, default_value = "pieces")]
        pieces: PathBuf,
        /// State text (inline)
        #[arg(long)]
        state: Option<String>,
        /// State from a file
        #[arg(long)]
        state_file: Option<PathBuf>,
        /// Question JSON file (array of questions)
        #[arg(long)]
        questions: Option<PathBuf>,
    },
    /// Evaluate decision accuracy on a labeled file.
    Eval {
        /// Labeled data file
        #[arg(short, long, default_value = "data/intent_test.txt")]
        data: PathBuf,
        /// Pieces directory
        #[arg(short, long, default_value = "pieces")]
        pieces: PathBuf,
    },
    /// Train decision head on labeled examples (supervised).
    TrainDecisions {
        /// Labeled training data file (format: text || urgent:1.0 || needs_human:0.0 || route:engineering || priority:high)
        #[arg(short, long, default_value = "data/labeled_training.txt")]
        data: PathBuf,
        /// Pieces directory (loads existing model)
        #[arg(short, long, default_value = "pieces")]
        pieces: PathBuf,
        /// Output directory for updated pieces
        #[arg(short, long, default_value = "pieces")]
        out: PathBuf,
        /// Learning rate
        #[arg(long, default_value = "1e-3")]
        lr: f32,
        /// Training epochs
        #[arg(long, default_value = "20")]
        epochs: usize,
        /// Batch size
        #[arg(long, default_value = "16")]
        batch_size: usize,
        /// Fine-tune encoder + route head for this many supervised epochs (0 = head only)
        #[arg(long, default_value = "0")]
        encoder_epochs: usize,
        /// Learning rate for supervised encoder fine-tuning
        #[arg(long, default_value = "0.002")]
        encoder_lr: f32,
    },
}

fn main() {
    let cli = Cli::parse();
    if let Err(e) = run(cli) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    match cli.command {
        Commands::Train { data, out, max_vocab, dim, layers, heads, epochs } => {
            train(data, out, max_vocab, dim, layers, heads, epochs)
        }
        Commands::TrainDecisions { data, pieces, out, lr, epochs, batch_size, encoder_epochs, encoder_lr } => {
            train_decisions(data, pieces, out, lr, epochs, batch_size, encoder_epochs, encoder_lr)
        }
        Commands::Decide { pieces, state, state_file, questions } => {
            decide(pieces, state, state_file, questions)
        }
        Commands::Eval { data, pieces } => eval(data, pieces),
    }
}

fn train(data: PathBuf, out: PathBuf, max_vocab: usize, dim: usize, layers: usize, heads: usize, epochs: usize) -> Result<(), Box<dyn std::error::Error>> {
    use mindex::train::{train_mlm, Trainer, default_corpus};
    use rand::prelude::*;

    // Collect training files
    let mut files: Vec<PathBuf> = Vec::new();
    collect_txt_files(&data, &mut files)?;

    // Build training corpus: user files + teacher distilled examples
    let mut corpus: Vec<String> = Vec::new();
    for f in &files {
        let text = fs::read_to_string(f)?;
        for line in text.lines() {
            if !line.trim().is_empty() { corpus.push(line.trim().to_string()); }
        }
    }
    // Always add teacher distilled examples for vocabulary and MLM training
    if corpus.is_empty() {
        corpus = default_corpus();
    } else {
        corpus.extend(default_corpus());
    }
    eprintln!("training corpus: {} sequences", corpus.len());

    // Train tokenizer on the corpus text
    let tok = Tokenizer::train_from_text(&corpus, max_vocab)?;
    eprintln!("trained tokenizer: {} tokens", tok.vocab_size());

    let hidden = dim * 2;
    let num_choices = 8;
    let max_seq = 64;
    let rng = &mut StdRng::seed_from_u64(42);

    // Build model
    let mut model = Model::new(
        ModelConfig { vocab_size: tok.vocab_size(), dim, num_layers: layers, num_heads: heads, hidden, max_seq, num_choices },
        rng,
        tok.clone(),
    );

    let trainer = Trainer { lr: 1e-3, batch_size: 8, mask_prob: 0.15, epochs, max_seq };
    let report = train_mlm(&mut model, &corpus, &trainer, rng);
    eprintln!("training done: final_loss={:.4}", report.final_loss);
    for (i, l) in report.epoch_losses.iter().enumerate() {
        eprintln!("  epoch {}: loss={:.4}", i, l);
    }

    // Save pieces
    fs::create_dir_all(&out)?;
    let tok_dir = out.join("tokenizer");
    fs::create_dir_all(&tok_dir)?;
    let tok_cfg = mindex::pieces::PieceConfig {
        name: "tokenizer".into(),
        r#type: "tokenizer".into(),
        version: "0.1.0".into(),
        params: serde_json::Value::Null,
    };
    tok_cfg.save(&tok_dir)?;
    tok.save(&tok_dir.join("vocab"))?;

    // encoder piece (config + weights)
    let enc_dir = out.join("encoder");
    fs::create_dir_all(&enc_dir)?;
    let enc_cfg = mindex::pieces::PieceConfig {
        name: "encoder".into(),
        r#type: "encoder".into(),
        version: "0.1.0".into(),
        params: serde_json::json!({ "dim": dim, "num_layers": layers, "num_heads": heads, "hidden": hidden }),
    };
    enc_cfg.save(&enc_dir)?;
    let enc_w = mindex::model::encoder_weights(&model.encoder);
    fs::write(enc_dir.join("weights.json"), serde_json::to_string_pretty(&enc_w)?)?;

    // head piece (config + weights)
    let head_dir = out.join("head");
    fs::create_dir_all(&head_dir)?;
    let head_cfg = mindex::pieces::PieceConfig {
        name: "head".into(),
        r#type: "head".into(),
        version: "0.1.0".into(),
        params: serde_json::json!({ "dim": dim, "num_choices": num_choices }),
    };
    head_cfg.save(&head_dir)?;
    let head_w = mindex::model::head_weights(&model.head);
    fs::write(head_dir.join("weights.json"), serde_json::to_string_pretty(&head_w)?)?;

    // full model bundle (includes embedding, pos, mlm_head) for coherent reload
    mindex::model::save_model(&model, out.join("full"))?;

    eprintln!("saved trained pieces to {:?}", out);
    Ok(())
}

fn decide(pieces: PathBuf, state: Option<String>, state_file: Option<PathBuf>, questions: Option<PathBuf>) -> Result<(), Box<dyn std::error::Error>> {
    let set = PieceSet::load_dir(&pieces)?;
    let runtime = Runtime::from_pieces(&set)?;

    let text = match (state, state_file) {
        (Some(s), _) => s,
        (None, Some(f)) => fs::read_to_string(&f)?,
        (None, None) => return Err("provide --state or --state-file".into()),
    };
    let state = State::text(text);

    let trained_routes: Vec<String> = set
        .get("head")
        .and_then(|p| p.config.params.get("routes"))
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
        .unwrap_or_default();
    let route_choices = if trained_routes.is_empty() {
        vec!["billing".to_string(), "technical".to_string(), "account".to_string(), "other".to_string()]
    } else {
        trained_routes
    };

    let questions: Vec<Question> = match questions {
        Some(qf) => {
            let arr: Vec<serde_json::Value> = serde_json::from_str(&fs::read_to_string(&qf)?)?;
            arr.into_iter().map(|v| question_from_value(v)).collect::<Result<Vec<_>, _>>()?
        }
        None => {
            vec![
                Question::noul("needs_human", "Does this need immediate human escalation?"),
                Question::choice("route", "Which team should handle this?", route_choices),
                Question::score("urgency", "How urgent is this?", vec!["low".into(), "medium".into(), "high".into()]),
                Question::thinking("think", "Think about the best action for this state."),
            ]
        }
    };

    let result = runtime.decide(&state, &questions);
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}

fn eval(data: PathBuf, pieces: PathBuf) -> Result<(), Box<dyn std::error::Error>> {
    let set = PieceSet::load_dir(&pieces)?;
    let runtime = Runtime::from_pieces(&set)?;
    let routes: Vec<String> = set
        .get("head")
        .and_then(|p| p.config.params.get("routes"))
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
        .unwrap_or_default();
    if routes.is_empty() {
        return Err("head piece has no trained routes; train decisions first".into());
    }
    let examples = Model::load_labeled_file(&data);
    if examples.is_empty() {
        return Err(format!("no labeled examples found in {:?}", data).into());
    }
    let levels = vec!["low".to_string(), "medium".to_string(), "high".to_string()];
    let mut route_correct = 0usize;
    let mut noul_correct = 0usize;
    let mut priority_correct = 0usize;
    let mut route_conf: Vec<f32> = Vec::new();
    let mut route_ok: Vec<bool> = Vec::new();
    let mut route_brier = 0.0f64;
    let mut route_total: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut route_right: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut route_confusion: std::collections::HashMap<(String, String), usize> = std::collections::HashMap::new();
    let mut noul_conf: Vec<f32> = Vec::new();
    let mut noul_ok: Vec<bool> = Vec::new();
    let mut noul_brier = 0.0f64;
    let mut priority_conf: Vec<f32> = Vec::new();
    let mut priority_ok: Vec<bool> = Vec::new();
    let mut priority_brier = 0.0f64;
    for ex in &examples {
        let state = State::text(ex.text.clone());
        let questions = vec![
            Question::noul("needs_human", "Does this need immediate human escalation?"),
            Question::choice("route", "Which intent is this?", routes.clone()),
            Question::score("priority", "How urgent is this?", levels.clone()),
        ];
        let result = runtime.decide(&state, &questions);
        for answer in &result.answers {
            match answer {
                Answer::Noul { noul, confidence, .. } => {
                    let pred = *noul >= 0.5;
                    let target = ex.needs_human >= 0.5;
                    let ok = pred == target;
                    if ok { noul_correct += 1; }
                    noul_conf.push(*confidence);
                    noul_ok.push(ok);
                    noul_brier += (*noul as f64 - ex.needs_human as f64).powi(2);
                }
                Answer::Choice { selected, probabilities, confidence, .. } => {
                    let ok = selected == &ex.route;
                    if ok { route_correct += 1; }
                    *route_total.entry(ex.route.clone()).or_insert(0) += 1;
                    if ok { *route_right.entry(ex.route.clone()).or_insert(0) += 1; }
                    *route_confusion.entry((ex.route.clone(), selected.clone())).or_insert(0) += 1;
                    route_conf.push(*confidence);
                    route_ok.push(ok);
                    route_brier += probabilities.iter().map(|(label, p)| {
                        let y = if label == &ex.route { 1.0 } else { 0.0 };
                        (*p as f64 - y).powi(2)
                    }).sum::<f64>();
                }
                Answer::Score { probabilities, confidence, .. } => {
                    if let Some((label, _)) = probabilities.iter().max_by(|a, b| a.1.total_cmp(&b.1)) {
                        let ok = label == &ex.priority;
                        if ok { priority_correct += 1; }
                        priority_conf.push(*confidence);
                        priority_ok.push(ok);
                        priority_brier += probabilities.iter().map(|(l, p)| {
                            let y = if l == &ex.priority { 1.0 } else { 0.0 };
                            (*p as f64 - y).powi(2)
                        }).sum::<f64>();
                    }
                }
                Answer::Thinking { .. } => {}
            }
        }
    }
    let n = examples.len() as f64;
    let mut per_route: Vec<(String, usize, usize)> = route_total.iter()
        .map(|(r, &tot)| (r.clone(), route_right.get(r).copied().unwrap_or(0), tot))
        .collect();
    per_route.sort_by(|a, b| {
        let aa = a.1 as f64 / a.2.max(1) as f64;
        let bb = b.1 as f64 / b.2.max(1) as f64;
        aa.partial_cmp(&bb).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.0.cmp(&b.0))
    });
    let route_accuracy: serde_json::Map<String, serde_json::Value> = per_route.iter()
        .map(|(r, right, tot)| (r.clone(), serde_json::json!({ "n": tot, "accuracy": *right as f64 / *tot as f64 })))
        .collect();
    let mut confusions: Vec<((String, String), usize)> = route_confusion.into_iter()
        .filter(|((t, p), _)| t != p)
        .collect();
    confusions.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let top_confusions: Vec<serde_json::Value> = confusions.iter().take(10)
        .map(|((t, p), c)| serde_json::json!({ "true": t, "predicted": p, "count": c }))
        .collect();
    let summary = serde_json::json!({
        "examples": examples.len(),
        "route_per_accuracy": route_accuracy,
        "route_top_confusions": top_confusions,
        "route_accuracy": route_correct as f64 / n,
        "needs_human_accuracy": noul_correct as f64 / n,
        "priority_accuracy": priority_correct as f64 / n,
        "route_ece": ece(&route_conf, &route_ok, 10),
        "route_brier": route_brier / n,
        "needs_human_ece": ece(&noul_conf, &noul_ok, 10),
        "needs_human_brier": noul_brier / n,
        "priority_ece": ece(&priority_conf, &priority_ok, 10),
        "priority_brier": priority_brier / n,
        "route_mean_confidence": mean(&route_conf),
        "priority_mean_confidence": mean(&priority_conf),
    });
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

fn mean(xs: &[f32]) -> f64 {
    if xs.is_empty() { return 0.0; }
    xs.iter().map(|x| *x as f64).sum::<f64>() / xs.len() as f64
}

/// Expected calibration error: weighted mean gap between confidence and accuracy.
fn ece(conf: &[f32], correct: &[bool], bins: usize) -> f64 {
    if conf.is_empty() { return 0.0; }
    let mut bin_conf = vec![0.0f64; bins];
    let mut bin_acc = vec![0.0f64; bins];
    let mut bin_cnt = vec![0usize; bins];
    for (c, ok) in conf.iter().zip(correct) {
        let b = ((c.clamp(0.0, 1.0) * bins as f32) as usize).min(bins - 1);
        bin_conf[b] += *c as f64;
        bin_acc[b] += if *ok { 1.0 } else { 0.0 };
        bin_cnt[b] += 1;
    }
    let total = conf.len() as f64;
    let mut out = 0.0;
    for b in 0..bins {
        if bin_cnt[b] == 0 { continue; }
        let avg_conf = bin_conf[b] / bin_cnt[b] as f64;
        let avg_acc = bin_acc[b] / bin_cnt[b] as f64;
        out += (bin_cnt[b] as f64 / total) * (avg_conf - avg_acc).abs();
    }
    out
}

fn init_pieces(out: PathBuf) -> Result<(), Box<dyn std::error::Error>> {
    fs::create_dir_all(&out)?;
    for (name, r#type) in [("tokenizer", "tokenizer"), ("encoder", "encoder"), ("head", "head")] {
        let dir = out.join(name);
        fs::create_dir_all(&dir)?;
        let cfg = mindex::pieces::PieceConfig {
            name: name.into(),
            r#type: r#type.into(),
            version: "0.1.0".into(),
            params: serde_json::Value::Null,
        };
        cfg.save(&dir)?;
    }
    eprintln!("initialized empty pieces at {:?}", out);
    Ok(())
}

fn collect_txt_files(dir: &PathBuf, out: &mut Vec<PathBuf>) -> Result<(), Box<dyn std::error::Error>> {
    if !dir.exists() {
        return Ok(());
    }
    if dir.is_file() {
        if dir.extension().map(|e| e == "txt").unwrap_or(false) {
            out.push(dir.clone());
        }
        return Ok(());
    }
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let p = entry.path();
        if p.is_dir() {
            collect_txt_files(&p, out)?;
        } else if p.extension().map(|e| e == "txt").unwrap_or(false) {
            out.push(p);
        }
    }
    Ok(())
}

fn question_from_value(v: serde_json::Value) -> Result<Question, Box<dyn std::error::Error>> {
    let qtype = v.get("type").and_then(|x| x.as_str()).ok_or("missing type")?;
    let id = v.get("id").and_then(|x| x.as_str()).unwrap_or("q").to_string();
    match qtype {
        "noul" => Ok(Question::noul(id, v.get("instructions").and_then(|x| x.as_str()).unwrap_or("").to_string())),
        "choice" => {
            let choices = v.get("choices").and_then(|x| x.as_array()).ok_or("missing choices")?;
            let choices: Vec<String> = choices.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect();
            Ok(Question::choice(id, v.get("instructions").and_then(|x| x.as_str()).unwrap_or("").to_string(), choices))
        }
        "score" => {
            let levels = v.get("levels").and_then(|x| x.as_array()).ok_or("missing levels")?;
            let levels: Vec<String> = levels.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect();
            Ok(Question::score(id, v.get("instructions").and_then(|x| x.as_str()).unwrap_or("").to_string(), levels))
        }
        "thinking" => Ok(Question::thinking(id, v.get("instructions").and_then(|x| x.as_str()).unwrap_or("").to_string())),
        t => Err(format!("unknown question type: {t}").into()),
    }
}

fn train_decisions(
    data: PathBuf,
    pieces: PathBuf,
    out: PathBuf,
    lr: f32,
    epochs: usize,
    batch_size: usize,
    encoder_epochs: usize,
    encoder_lr: f32,
) -> Result<(), Box<dyn std::error::Error>> {
    // Load labeled examples
    let examples = Model::load_labeled_file(&data);
    if examples.is_empty() {
        return Err(format!("no labeled examples found in {:?}", data).into());
    }
    eprintln!("loaded {} labeled examples", examples.len());

    // Hold out a small slice (every 12th row) for temperature calibration.
    let mut train_examples: Vec<_> = Vec::new();
    let mut calib_examples: Vec<_> = Vec::new();
    for (i, ex) in examples.iter().cloned().enumerate() {
        if i % 12 == 0 {
            calib_examples.push(ex);
        } else {
            train_examples.push(ex);
        }
    }
    if calib_examples.len() < 50 {
        calib_examples = examples.clone();
        train_examples = examples.clone();
    }
    eprintln!("training on {} examples, calibrating on {}", train_examples.len(), calib_examples.len());

    // Load existing model pieces
    let set = PieceSet::load_dir(&pieces)?;
    let mut runtime = Runtime::from_pieces(&set)?;

    // Optional supervised fine-tuning of encoder + route head.
    if encoder_epochs > 0 {
        eprintln!("fine-tuning encoder for {} epochs (lr {})", encoder_epochs, encoder_lr);
        let report = mindex::train::train_supervised(
            &mut runtime.model,
            &train_examples,
            encoder_lr,
            encoder_epochs,
            batch_size,
            &mut rand::rngs::StdRng::seed_from_u64(43),
        );
        for (i, l) in report.epoch_losses.iter().enumerate() {
            eprintln!("  encoder epoch {}: loss={:.4}", i, l);
        }
        eprintln!("encoder fine-tuning done: final_loss={:.4}", report.final_loss);
    }

    // Train decision head (encoder frozen)
    let trainer = mindex::model::DecisionTrainer { lr, epochs, batch_size };
    let losses = runtime.model.train_decision_head(
        &train_examples,
        &trainer,
        &mut rand::rngs::StdRng::seed_from_u64(42),
    );

    // Save updated pieces
    std::fs::create_dir_all(&out)?;
    mindex::model::save_model(&runtime.model, out.join("full"))?;

    // Copy tokenizer piece from input (unchanged by decision training)
    let tok_src = pieces.join("tokenizer");
    let tok_dst = out.join("tokenizer");
    if tok_src.exists() {
        copy_dir_recursive(&tok_src, &tok_dst)?;
    } else {
        // Fallback: save tokenizer from the runtime model
        let tok_cfg = mindex::pieces::PieceConfig {
            name: "tokenizer".into(),
            r#type: "tokenizer".into(),
            version: "0.1.0".into(),
            params: serde_json::Value::Null,
        };
        tok_cfg.save(&tok_dst)?;
        runtime.model.tok.save(&tok_dst.join("vocab"))?;
    }

    // encoder piece (config + weights)
    let enc_dir = out.join("encoder");
    std::fs::create_dir_all(&enc_dir)?;
    let enc_cfg = mindex::pieces::PieceConfig {
        name: "encoder".into(),
        r#type: "encoder".into(),
        version: "0.1.0".into(),
        params: serde_json::json!({
            "dim": runtime.model.config.dim,
            "num_layers": runtime.model.config.num_layers,
            "num_heads": runtime.model.config.num_heads,
            "hidden": runtime.model.config.hidden,
        }),
    };
    enc_cfg.save(&enc_dir)?;
    let enc_w = mindex::model::encoder_weights(&runtime.model.encoder);
    std::fs::write(enc_dir.join("weights.json"), serde_json::to_string_pretty(&enc_w)?)?;

    // head piece (config + weights)
    let head_dir = out.join("head");
    std::fs::create_dir_all(&head_dir)?;
    let mut routes: Vec<String> = examples.iter().map(|e| e.route.clone()).collect();
    routes.sort();
    routes.dedup();
    let head_cfg = mindex::pieces::PieceConfig {
        name: "head".into(),
        r#type: "head".into(),
        version: "0.1.0".into(),
        params: serde_json::json!({
            "dim": runtime.model.config.dim,
            "num_choices": runtime.model.config.num_choices,
            "routes": routes
        }),
    };
    head_cfg.save(&head_dir)?;
    let head_w = mindex::model::head_weights(&runtime.model.head);
    std::fs::write(head_dir.join("weights.json"), serde_json::to_string_pretty(&head_w)?)?;

    // Fit per-head temperatures on held-out calibration data.
    let (tn, tc, ts) = runtime.model.fit_temperatures(&calib_examples);
    eprintln!("temperatures: noul={:.3} choice={:.3} score={:.3}", tn, tc, ts);

    // Report
    eprintln!("decision training done: final_loss={:.4}", losses.last().unwrap_or(&0.0));
    for (i, l) in losses.iter().enumerate() {
        eprintln!("  epoch {}: loss={:.4}", i, l);
    }
    eprintln!("saved updated pieces to {:?}", out);
    Ok(())
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), Box<dyn std::error::Error>> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let ty = entry.file_type()?;
        let dest_path = dst.join(entry.file_name());
        if ty.is_dir() {
            copy_dir_recursive(&entry.path(), &dest_path)?;
        } else {
            fs::copy(entry.path(), dest_path)?;
        }
    }
    Ok(())
}
