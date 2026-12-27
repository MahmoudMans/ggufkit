//! Zero-copy GGUF v2/v3 binary format parser.

pub mod header;

pub use header::{GgufHeader, GGUF_HEADER_SIZE, GGUF_MAGIC};
