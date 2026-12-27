//! `ggufkit` — GGUF memory calculator, inspector, verifier, and pure-Rust inference engine.

pub mod cli;
pub mod error;
pub mod fit;
pub mod gguf;
pub mod tui;
pub mod verify;

pub use error::{GgufError, Result};
