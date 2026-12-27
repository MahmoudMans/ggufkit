//! Error types for `ggufkit`.

use std::io;
use thiserror::Error;

/// Convenience result alias using [`GgufError`].
pub type Result<T> = std::result::Result<T, GgufError>;

/// Errors produced while parsing, verifying, inspecting, or running GGUF models.
#[derive(Debug, Error)]
pub enum GgufError {
    /// Underlying filesystem or mapping I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),

    /// File header does not begin with the `GGUF` magic bytes.
    #[error("invalid GGUF magic bytes: expected \"GGUF\", got {0:?}")]
    InvalidMagic([u8; 4]),

    /// GGUF format version is not supported (must be 2 or 3).
    #[error("unsupported GGUF version: {0} (expected 2 or 3)")]
    UnsupportedVersion(u32),

    /// Input ended before the expected number of bytes could be read.
    #[error("unexpected EOF at offset {offset}: needed {needed} bytes, remaining {remaining}")]
    UnexpectedEof {
        offset: usize,
        needed: usize,
        remaining: usize,
    },

    /// A GGUF string contained invalid UTF-8 bytes.
    #[error("invalid UTF-8 string in GGUF metadata or tensor directory")]
    InvalidUtf8,

    /// A GGUF `BOOL` metadata value was neither `0` nor `1`.
    #[error("invalid GGUF bool value: {0} (expected 0 or 1)")]
    InvalidBool(u8),

    /// Encountered an unrecognized GGUF metadata value type identifier.
    #[error("unknown GGUF value type: {0}")]
    UnknownValueType(u32),

    /// Encountered an unrecognized GGML tensor quantization type identifier.
    #[error("unknown GGML tensor type: {0}")]
    UnknownGgmlType(u32),

    /// Nested GGUF array exceeded the allowed recursion depth.
    #[error("GGUF array recursion depth exceeded limit of {0}")]
    RecursionLimitExceeded(usize),

    /// Length, count, or offset computation overflowed or exceeded remaining bytes.
    #[error("bounds or arithmetic overflow: {0}")]
    BoundsOverflow(String),

    /// Alignment value is invalid (e.g. zero or not a power of two).
    #[error("invalid GGUF alignment: {0} (must be a non-zero power of two)")]
    InvalidAlignment(usize),

    /// Tensor data section start is not properly aligned.
    #[error("misaligned tensor data section: offset {offset} is not aligned to {alignment}")]
    MisalignedTensorData { offset: usize, alignment: usize },

    /// Tensor dimensions are invalid (e.g. zero dims, excessive rank, or zero length).
    #[error("invalid dimensions for tensor '{name}': {reason}")]
    InvalidTensorDimensions { name: String, reason: String },

    /// Tensor element count is not divisible by its quantization block size.
    #[error("tensor '{name}' element count {elements} is not divisible by block size {block_elems} ({ggml_type})")]
    TensorBlockAlignment {
        name: String,
        elements: u64,
        block_elems: usize,
        ggml_type: String,
    },

    /// Tensor byte range extends past the end of the file.
    #[error("tensor '{name}' byte range [{start}, {end}) exceeds file length {file_len}")]
    TensorOutOfBounds {
        name: String,
        start: u64,
        end: u64,
        file_len: u64,
    },

    /// Two tensors occupy overlapping byte ranges in the tensor data section.
    #[error("overlapping tensors: '{first}' [{first_start}, {first_end}) and '{second}' [{second_start}, {second_end})")]
    OverlappingTensors {
        first: String,
        first_start: u64,
        first_end: u64,
        second: String,
        second_start: u64,
        second_end: u64,
    },

    /// Required metadata key was missing from the GGUF file.
    #[error("missing required metadata key: '{0}'")]
    MissingMetadata(String),

    /// Metadata key existed but did not match the expected value type.
    #[error("invalid metadata type for key '{key}': expected {expected}, got {actual}")]
    InvalidMetadataType {
        key: String,
        expected: &'static str,
        actual: String,
    },

    /// Required tensor was missing from the GGUF tensor directory.
    #[error("missing required tensor: '{0}'")]
    MissingTensor(String),

    /// Model architecture is not supported by the inference engine.
    #[error("unsupported model architecture: '{0}'")]
    UnsupportedArchitecture(String),

    /// Tensor shape did not match the shape expected by the model architecture.
    #[error("tensor '{name}' shape mismatch: expected {expected}, got {actual}")]
    ShapeMismatch {
        name: String,
        expected: String,
        actual: String,
    },

    /// Quantization format is recognized for inspection/fit but unsupported for inference kernels.
    #[error("unsupported quantization type for inference: {0}")]
    UnsupportedQuantType(String),

    /// Caller or CLI passed an invalid argument.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// Error encountered during transformer forward pass or generation.
    #[error("inference error: {0}")]
    Inference(String),

    /// Error encountered while loading, encoding, or decoding the embedded tokenizer.
    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    /// Subcommand or feature has not been implemented yet in the current milestone.
    #[error("not yet implemented: {0}")]
    NotYetImplemented(&'static str),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_error_variants_cleanly() {
        let magic = GgufError::InvalidMagic(*b"NOPE");
        assert!(magic.to_string().contains("GGUF"));

        let version = GgufError::UnsupportedVersion(9);
        assert_eq!(
            version.to_string(),
            "unsupported GGUF version: 9 (expected 2 or 3)"
        );

        let eof = GgufError::UnexpectedEof {
            offset: 4,
            needed: 8,
            remaining: 2,
        };
        assert!(eof.to_string().contains("offset 4"));
        assert!(eof.to_string().contains("needed 8"));
        assert!(eof.to_string().contains("remaining 2"));

        let not_impl = GgufError::NotYetImplemented("fit");
        assert_eq!(not_impl.to_string(), "not yet implemented: fit");

        let shape = GgufError::ShapeMismatch {
            name: "blk.0.attn_q.weight".to_string(),
            expected: "[64, 64]".to_string(),
            actual: "[32, 64]".to_string(),
        };
        assert_eq!(
            shape.to_string(),
            "tensor 'blk.0.attn_q.weight' shape mismatch: expected [64, 64], got [32, 64]"
        );
    }

    #[test]
    fn converts_from_io_error() {
        let io_err = io::Error::new(io::ErrorKind::NotFound, "missing file");
        let err: GgufError = io_err.into();
        assert!(matches!(err, GgufError::Io(_)));
        assert!(err.to_string().contains("missing file"));
    }
}
