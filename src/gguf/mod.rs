//! Zero-copy GGUF v2/v3 binary format parser.

pub mod header;
pub mod reader;
pub mod tensor;
pub mod value;

pub use header::{GgufHeader, GGUF_HEADER_SIZE, GGUF_MAGIC};
pub use reader::{align_up, GgufFile, DEFAULT_ALIGNMENT};
pub use tensor::{GgmlType, TensorInfo, MAX_TENSOR_DIMS};
pub use value::{GgufValue, GgufValueType, MAX_ARRAY_DEPTH};
