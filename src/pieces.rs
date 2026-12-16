//! File-based modular pieces.
//! Each piece is a directory: config.json + optional weight shards.
//! Pieces can be swapped independently without touching the runtime.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Error, Debug)]
pub enum PiecesError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("piece not found: {0}")]
    PieceNotFound(String),
    #[error("invalid config: {0}")]
    InvalidConfig(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PieceConfig {
    pub name: String,
    pub r#type: String,
    pub version: String,
    pub params: serde_json::Value,
}

impl PieceConfig {
    pub fn load<P: AsRef<Path>>(dir: P) -> Result<Self, PiecesError> {
        let dir = dir.as_ref();
        let path = dir.join("config.json");
        if !path.exists() {
            return Err(PiecesError::PieceNotFound(dir.display().to_string()));
        }
        let text = fs::read_to_string(&path)?;
        serde_json::from_str(&text).map_err(|e| PiecesError::InvalidConfig(e.to_string()))
    }

    pub fn save<P: AsRef<Path>>(&self, dir: P) -> Result<(), PiecesError> {
        let dir = dir.as_ref();
        fs::create_dir_all(dir)?;
        let text = serde_json::to_string_pretty(self).map_err(|e| PiecesError::InvalidConfig(e.to_string()))?;
        fs::write(dir.join("config.json"), text)?;
        Ok(())
    }
}

/// A named, swappable piece.
#[derive(Debug, Clone)]
pub struct Piece {
    pub config: PieceConfig,
    pub dir: PathBuf,
}

impl Piece {
    pub fn load<P: AsRef<Path>>(dir: P) -> Result<Self, PiecesError> {
        let dir = dir.as_ref().to_path_buf();
        let config = PieceConfig::load(&dir)?;
        Ok(Piece { config, dir })
    }
}

/// A set of named pieces assembled into a model runtime.
#[derive(Debug, Clone)]
pub struct PieceSet {
    pub pieces: BTreeMap<String, Piece>,
}

impl PieceSet {
    pub fn new() -> Self {
        PieceSet { pieces: BTreeMap::new() }
    }

    pub fn add(&mut self, name: &str, piece: Piece) {
        self.pieces.insert(name.to_string(), piece);
    }

    pub fn get(&self, name: &str) -> Option<&Piece> {
        self.pieces.get(name)
    }

    pub fn load_dir<P: AsRef<Path>>(root: P) -> Result<Self, PiecesError> {
        let root = root.as_ref();
        let mut set = Self::new();
        for entry in fs::read_dir(root)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() {
                if let Ok(piece) = Piece::load(&path) {
                    let name = piece.config.name.clone();
                    set.add(&name, piece);
                }
            }
        }
        Ok(set)
    }
}
