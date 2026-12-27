//! Zero-copy GGUF v2/v3 binary format parser.

pub mod header;
pub mod tensor;
pub mod value;

pub use header::{GgufHeader, GGUF_HEADER_SIZE, GGUF_MAGIC};
pub use tensor::{GgmlType, TensorInfo, MAX_TENSOR_DIMS};
pub use value::{GgufValue, GgufValueType, MAX_ARRAY_DEPTH};
