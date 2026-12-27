//! `ggufkit` — GGUF memory calculator, inspector, verifier, and pure-Rust inference engine.

pub mod cli;
pub mod error;
pub mod gguf;

pub use error::{GgufError, Result};
