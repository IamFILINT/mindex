//! File-based vocabulary and tokenizer.
//! Trained from plain-text data by counting tokens; saved to vocab/.
//! New vocabularies use BPE-style subword pieces with a character fallback.
//! Older word-level vocabularies still load and encode the same way.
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
    /// True for subword vocabularies trained by this version.
    /// False (default) keeps older word-level checkpoints unchanged.
    #[serde(default)]
    pub subword: bool,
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
            subword: false,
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
    /// Builds a subword vocabulary with BPE-style merges and a character fallback.
    pub fn train_from_text(texts: &[String], max_vocab: usize) -> Result<Self, TokenizerError> {
        let mut word_counts: HashMap<String, usize> = HashMap::new();
        for text in texts {
            let norm = normalize_text(text);
            for word in norm.split_whitespace() {
                *word_counts.entry(word.to_string()).or_insert(0) += 1;
            }
        }
        if word_counts.is_empty() {
            return Ok(Self::new());
        }

        // Count starting symbols: first letter has a word-start marker, others are plain chars.
        let mut sym_freq: HashMap<String, usize> = HashMap::new();
        for (word, &freq) in &word_counts {
            for ch in word.chars() {
                *sym_freq.entry(ch.to_string()).or_insert(0) += freq;
                *sym_freq.entry(format!("▁{ch}")).or_insert(0) += freq;
            }
        }

        let mut tok = Self::new();
        tok.subword = true;
        let budget = max_vocab.saturating_sub(tok.vocab.len());
        let mut initial: Vec<(String, usize)> = sym_freq.into_iter().collect();
        initial.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut symbols: Vec<String> = Vec::new();
        let mut symbol_ids: HashMap<String, u32> = HashMap::new();
        for (sym, _) in initial.into_iter().take(budget) {
            let id = symbols.len() as u32;
            symbol_ids.insert(sym.clone(), id);
            symbols.push(sym);
        }
        tok.add_tokens(&symbols);

        // Represent each unique word as symbol IDs, weighted by its frequency.
        let mut forms: Vec<(Vec<u32>, usize)> = Vec::new();
        let mut words: Vec<(String, usize)> = word_counts.into_iter().collect();
        words.sort_by(|a, b| a.0.cmp(&b.0));
        for (word, freq) in words {
            let mut syms = Vec::with_capacity(word.chars().count());
            let mut ok = true;
            for (i, ch) in word.chars().enumerate() {
                let sym = if i == 0 { format!("▁{ch}") } else { ch.to_string() };
                match symbol_ids.get(&sym) {
                    Some(&id) => syms.push(id),
                    None => { ok = false; break; }
                }
            }
            if ok && !syms.is_empty() {
                forms.push((syms, freq));
            }
        }

        // Merge the most frequent adjacent pair until the vocab budget is full.
        while tok.vocab_size() < max_vocab {
            let mut pair_counts: HashMap<(u32, u32), usize> = HashMap::new();
            for (syms, freq) in &forms {
                for i in 0..syms.len().saturating_sub(1) {
                    *pair_counts.entry((syms[i], syms[i + 1])).or_insert(0) += freq;
                }
            }
            let mut best: Option<(u32, u32, usize)> = None;
            for (&(a, b), &count) in &pair_counts {
                if count < 2 { continue; }
                let better = match best {
                    None => true,
                    Some((ba, bb, bc)) => {
                        count > bc || (count == bc && (
                            symbols[a as usize].as_str(), symbols[b as usize].as_str()
                        ) < (
                            symbols[ba as usize].as_str(), symbols[bb as usize].as_str()
                        ))
                    }
                };
                if better { best = Some((a, b, count)); }
            }
            let (a, b, _) = match best {
                Some(v) => v,
                None => break,
            };
            let new_tok = format!("{}{}", symbols[a as usize], symbols[b as usize]);
            if tok.vocab.contains_key(&new_tok) { break; }
            let new_id = symbols.len() as u32;
            symbols.push(new_tok.clone());
            tok.add_tokens(&[new_tok]);
            for (syms, _) in forms.iter_mut() {
                let mut merged = Vec::with_capacity(syms.len());
                let mut i = 0;
                while i < syms.len() {
                    if i + 1 < syms.len() && syms[i] == a && syms[i + 1] == b {
                        merged.push(new_id);
                        i += 2;
                    } else {
                        merged.push(syms[i]);
                        i += 1;
                    }
                }
                *syms = merged;
            }
        }
        Ok(tok)
    }

    /// Train from plain-text files.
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
        if self.subword {
            return self.encode_subword(text);
        }
        let mut ids = vec![self.vocab[Self::BOS]];
        for word in text.split_whitespace() {
            ids.push(*self.vocab.get(word).unwrap_or(&self.vocab[Self::UNK]));
        }
        ids.push(self.vocab[Self::EOS]);
        ids
    }

    /// Greedy longest-match encoding over the subword vocabulary.
    /// Unknown words fall back to known character pieces instead of a single [UNK].
    fn encode_subword(&self, text: &str) -> Vec<usize> {
        let mut ids = vec![self.vocab[Self::BOS]];
        let norm = normalize_text(text);
        for word in norm.split_whitespace() {
            let s = format!("▁{word}");
            let mut bounds: Vec<usize> = s.char_indices().map(|(i, _)| i).collect();
            bounds.push(s.len());
            let mut bi = 0usize;
            while bi + 1 < bounds.len() {
                let mut found: Option<(usize, usize)> = None;
                for ej in (bi + 1..bounds.len()).rev() {
                    if let Some(&id) = self.vocab.get(&s[bounds[bi]..bounds[ej]]) {
                        found = Some((id, ej));
                        break;
                    }
                }
                if let Some((id, ej)) = found {
                    ids.push(id);
                    bi = ej;
                } else {
                    ids.push(self.id_of(&s[bounds[bi]..bounds[bi + 1]]));
                    bi += 1;
                }
            }
        }
        ids.push(self.vocab[Self::EOS]);
        ids
    }

    pub fn encode_ids(&self, ids: &[usize]) -> Vec<usize> {
        ids.to_vec()
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        if self.subword {
            let mut joined = String::new();
            for &id in ids {
                if id < self.inv_vocab.len() {
                    let tok = &self.inv_vocab[id];
                    if tok == Self::BOS || tok == Self::EOS || tok == Self::PAD || tok == Self::MASK {
                        continue;
                    }
                    joined.push_str(tok);
                } else {
                    joined.push_str(Self::UNK);
                }
            }
            return joined.replace('▁', " ").split_whitespace().collect::<Vec<_>>().join(" ");
        }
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

/// Lowercase ASCII text and turn punctuation and other symbols into spaces.
fn normalize_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last_space = true;
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            last_space = false;
        } else if !last_space {
            out.push(' ');
            last_space = true;
        }
    }
    out
}
