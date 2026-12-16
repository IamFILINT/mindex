//! CLI for mindex: train from your own data, then run decisions.

use clap::{Parser, Subcommand};
use mindex::model::{Model, ModelConfig};
use mindex::pieces::PieceSet;
use mindex::state::{Question, State};
use mindex::tokenizer::Tokenizer;
use mindex::Runtime;
use std::fs;
use std::path::PathBuf;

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
    /// Initialize empty pieces directory with example configs.
    Init {
        #[arg(short, long, default_value = "pieces")]
        out: PathBuf,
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
        Commands::Train { data, out, max_vocab, dim, layers, heads } => {
            train(data, out, max_vocab, dim, layers, heads)
        }
        Commands::Decide { pieces, state, state_file, questions } => {
            decide(pieces, state, state_file, questions)
        }
        Commands::Init { out } => init_pieces(out),
    }
}

fn train(data: PathBuf, out: PathBuf, max_vocab: usize, dim: usize, layers: usize, heads: usize) -> Result<(), Box<dyn std::error::Error>> {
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

    let trainer = Trainer { lr: 1e-3, batch_size: 8, mask_prob: 0.15, epochs: 10, max_seq };
    let report = train_mlm(&mut model, &corpus, &trainer, rng);
    eprintln!("training done: final_loss={:.4}", report.final_loss);
    for (i, l) in report.epoch_losses.iter().enumerate() {
        eprintln!("  epoch {}: loss={:.4}", i, l);
    }

    let trainer = Trainer { lr: 1e-3, batch_size: 8, mask_prob: 0.15, epochs: 10, max_seq };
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

    let questions: Vec<Question> = match questions {
        Some(qf) => {
            let arr: Vec<serde_json::Value> = serde_json::from_str(&fs::read_to_string(&qf)?)?;
            arr.into_iter().map(|v| question_from_value(v)).collect::<Result<Vec<_>, _>>()?
        }
        None => {
            vec![
                Question::noul("needs_human", "Does this need immediate human escalation?"),
                Question::choice("route", "Which team should handle this?", vec!["billing".into(), "technical".into(), "account".into(), "other".into()]),
                Question::score("urgency", "How urgent is this?", vec!["low".into(), "medium".into(), "high".into()]),
                Question::thinking("think", "Think about the best action for this state."),
            ]
        }
    };

    let result = runtime.decide(&state, &questions);
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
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
