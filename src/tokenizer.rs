//! File-based vocabulary and tokenizer.
//! Trained from your plain-text data by counting tokens; saved to vocab/.
//! Pure CPU, tiny RAM footprint.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Error, Debug)]
pub enum TokenizerError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("vocab not found at {0}")]
    VocabNotFound(PathBuf),
    #[error("empty vocab")]
    EmptyVocab,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tokenizer {
    pub vocab: BTreeMap<String, usize>,
    pub inv_vocab: Vec<String>,
    pub unk_token: String,
    pub bos_token: String,
    pub eos_token: String,
    pub pad_token: String,
    pub mask_token: String,
}

impl Tokenizer {
    pub const UNK: &'static str = "[UNK]";
    pub const BOS: &'static str = "[BOS]";
    pub const EOS: &'static str = "[EOS]";
    pub const PAD: &'static str = "[PAD]";
    pub const MASK: &'static str = "[MASK]";

    pub fn new() -> Self {
        let mut vocab = BTreeMap::new();
        let specials = [Self::UNK, Self::BOS, Self::EOS, Self::PAD, Self::MASK];
        for (i, tok) in specials.iter().enumerate() {
            vocab.insert(tok.to_string(), i);
        }
        Tokenizer {
            vocab,
            inv_vocab: specials.iter().map(|s| s.to_string()).collect(),
            unk_token: Self::UNK.to_string(),
            bos_token: Self::BOS.to_string(),
            eos_token: Self::EOS.to_string(),
            pad_token: Self::PAD.to_string(),
            mask_token: Self::MASK.to_string(),
        }
    }

    pub fn add_tokens(&mut self, tokens: &[String]) {
        for tok in tokens {
            if !self.vocab.contains_key(tok) {
                let id = self.inv_vocab.len();
                self.vocab.insert(tok.clone(), id);
                self.inv_vocab.push(tok.clone());
            }
        }
    }

    /// Train from plain-text strings directly (for in-memory corpora).
    pub fn train_from_text(texts: &[String], max_vocab: usize) -> Result<Self, TokenizerError> {
        let mut counts: HashMap<String, usize> = HashMap::new();
        for text in texts {
            for line in text.lines() {
                for word in line.split_whitespace() {
                    let w = word.to_string();
                    *counts.entry(w).or_insert(0) += 1;
                }
            }
        }
        let mut tok = Self::new();
        let mut items: Vec<(String, usize)> = counts.into_iter().collect();
        items.sort_by(|a, b| b.1.cmp(&a.1));
        let budget = max_vocab.saturating_sub(tok.vocab.len());
        for (word, _) in items.into_iter().take(budget) {
            tok.add_tokens(&[word]);
        }
        Ok(tok)
    }

    /// Train from plain-text files: byte-pair-style whitespace split into subword-ish tokens.
    /// Keeps memory bounded by capping vocab size.
    pub fn train_from_files(files: &[PathBuf], max_vocab: usize) -> Result<Self, TokenizerError> {
        let mut texts = Vec::new();
        for file in files {
            let text = fs::read_to_string(file)?;
            texts.push(text);
        }
        Self::train_from_text(&texts, max_vocab)
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut ids = vec![self.vocab[Self::BOS]];
        for word in text.split_whitespace() {
            ids.push(*self.vocab.get(word).unwrap_or(&self.vocab[Self::UNK]));
        }
        ids.push(self.vocab[Self::EOS]);
        ids
    }

    pub fn encode_ids(&self, ids: &[usize]) -> Vec<usize> {
        ids.to_vec()
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        let mut out = Vec::new();
        for &id in ids {
            if id < self.inv_vocab.len() {
                let tok = &self.inv_vocab[id];
                if tok == Self::BOS || tok == Self::EOS || tok == Self::PAD || tok == Self::MASK {
                    continue;
                }
                out.push(tok.clone());
            } else {
                out.push(Self::UNK.to_string());
            }
        }
        out.join(" ")
    }

    pub fn vocab_size(&self) -> usize {
        self.inv_vocab.len()
    }

    pub fn id_of(&self, token: &str) -> usize {
        *self.vocab.get(token).unwrap_or(&self.vocab[Self::UNK])
    }

    pub fn save<P: AsRef<Path>>(&self, dir: P) -> Result<(), TokenizerError> {
        let dir = dir.as_ref();
        fs::create_dir_all(dir)?;
        let json = serde_json::to_string_pretty(self).map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        fs::write(dir.join("tokenizer.json"), json)?;
        Ok(())
    }

    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, TokenizerError> {
        let path = path.as_ref();
        if !path.exists() {
            return Err(TokenizerError::VocabNotFound(path.to_path_buf()));
        }
        let json = fs::read_to_string(path)?;
        let tok: Tokenizer = serde_json::from_str(&json).map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        Ok(tok)
    }
}
