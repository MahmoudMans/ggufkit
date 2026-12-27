//! Pure-Rust Llama and Qwen2 transformer model configuration, KV-cache, and forward pass.

pub mod config;

pub use config::{ModelArchitecture, ModelConfig, DEFAULT_ROPE_FREQ_BASE};
