//! Structural integrity, bounds, alignment, overlap, and SHA-256 verifier for GGUF files.

use std::collections::HashSet;
use std::fmt;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::error::{GgufError, Result};
use crate::gguf::GgufFile;

/// Streaming buffer size used when computing file SHA-256 digests (`64 KiB`).
const SHA256_BUF_SIZE: usize = 64 * 1024;

/// Single structural or integrity issue found while verifying a GGUF file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum VerifyIssue {
    /// `tensor_data_start` is not a multiple of the effective alignment.
    MisalignedDataStart {
        tensor_data_start: u64,
        alignment: usize,
    },
    /// A tensor's relative offset is not a multiple of the effective alignment.
    MisalignedTensor {
        name: String,
        offset: u64,
        alignment: usize,
    },
    /// A tensor has invalid dimensions or zero elements.
    InvalidElements { name: String, reason: String },
    /// A tensor's element count is not divisible by its quantization block size.
    BlockAlignment {
        name: String,
        elements: u64,
        block_elems: usize,
        ggml_type: String,
    },
    /// A tensor's byte range extends beyond EOF.
    OutOfBounds {
        name: String,
        start: u64,
        end: u64,
        file_len: u64,
    },
    /// Offset or size arithmetic overflowed `u64`.
    Overflow { name: String, detail: String },
    /// Two tensors occupy overlapping byte ranges in the tensor data section.
    Overlap {
        first: String,
        first_start: u64,
        first_end: u64,
        second: String,
        second_start: u64,
        second_end: u64,
    },
    /// A metadata key appears more than once in the GGUF metadata directory.
    DuplicateMetadataKey { key: String },
    /// A tensor name appears more than once in the GGUF tensor directory.
    DuplicateTensor { name: String },
}

impl fmt::Display for VerifyIssue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MisalignedDataStart {
                tensor_data_start,
                alignment,
            } => write!(
                f,
                "tensor_data_start ({tensor_data_start}) is not aligned to {alignment} bytes"
            ),
            Self::MisalignedTensor {
                name,
                offset,
                alignment,
            } => write!(
                f,
                "tensor '{name}' offset ({offset}) is not aligned to {alignment} bytes"
            ),
            Self::InvalidElements { name, reason } => {
                write!(f, "tensor '{name}' has invalid dimensions: {reason}")
            }
            Self::BlockAlignment {
                name,
                elements,
                block_elems,
                ggml_type,
            } => write!(
                f,
                "tensor '{name}' has {elements} elements, not divisible by {block_elems} ({ggml_type})"
            ),
            Self::OutOfBounds {
                name,
                start,
                end,
                file_len,
            } => write!(
                f,
                "tensor '{name}' range [{start}, {end}) exceeds file length {file_len}"
            ),
            Self::Overflow { name, detail } => {
                write!(f, "tensor '{name}' arithmetic overflow: {detail}")
            }
            Self::Overlap {
                first,
                first_start,
                first_end,
                second,
                second_start,
                second_end,
            } => write!(
                f,
                "overlap between '{first}' [{first_start}, {first_end}) and '{second}' [{second_start}, {second_end})"
            ),
            Self::DuplicateMetadataKey { key } => {
                write!(f, "duplicate metadata key '{key}'")
            }
            Self::DuplicateTensor { name } => {
                write!(f, "duplicate tensor name '{name}'")
            }
        }
    }
}

/// Structured integrity verification report for a GGUF file.
#[derive(Debug, Clone, Serialize)]
pub struct VerifyReport {
    /// Filesystem path when verified via [`verify_gguf`], or `None` for in-memory files.
    pub path: Option<String>,
    /// GGUF format version (`2` or `3`).
    pub version: u32,
    /// Total file size in bytes.
    pub file_len: u64,
    /// Effective tensor alignment in bytes.
    pub alignment: usize,
    /// Aligned starting offset of the tensor data section.
    pub tensor_data_start: u64,
    /// Number of tensors inspected.
    pub tensor_count: usize,
    /// Sum of valid tensor payload sizes in bytes.
    pub total_tensor_bytes: u64,
    /// Optional lowercase hex SHA-256 digest of the full file.
    pub sha256: Option<String>,
    /// `true` if zero integrity issues were detected.
    pub ok: bool,
    /// List of all detected structural/bounds/overlap issues.
    pub issues: Vec<VerifyIssue>,
}

impl fmt::Display for VerifyReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let status = if self.ok { "OK" } else { "FAILED" };
        if let Some(path) = &self.path {
            writeln!(f, "Verify: {status} ({path})")?;
        } else {
            writeln!(f, "Verify: {status}")?;
        }
        writeln!(
            f,
            "GGUF v{} | {} bytes | align {} | data_start {} | {} tensors ({} payload bytes)",
            self.version,
            self.file_len,
            self.alignment,
            self.tensor_data_start,
            self.tensor_count,
            self.total_tensor_bytes,
        )?;
        if let Some(digest) = &self.sha256 {
            writeln!(f, "SHA-256: {digest}")?;
        }
        if !self.issues.is_empty() {
            writeln!(f, "Issues ({}):", self.issues.len())?;
            for issue in &self.issues {
                writeln!(f, "  - {issue}")?;
            }
        }
        Ok(())
    }
}

/// Verifies alignment, block divisibility, bounds, and non-overlapping tensor ranges of `gguf`.
pub fn verify_gguf_file(gguf: &GgufFile) -> VerifyReport {
    let mut issues = Vec::new();
    let alignment = gguf.alignment();
    let align_u64 = alignment as u64;
    let data_start = gguf.tensor_data_start();
    let file_len = gguf.file_len();

    if alignment == 0 || !data_start.is_multiple_of(align_u64) {
        issues.push(VerifyIssue::MisalignedDataStart {
            tensor_data_start: data_start,
            alignment,
        });
    }

    let mut seen_keys: HashSet<&str> = HashSet::with_capacity(gguf.metadata().len());
    for (key, _) in gguf.metadata() {
        if !seen_keys.insert(key.as_str()) {
            issues.push(VerifyIssue::DuplicateMetadataKey { key: key.clone() });
        }
    }

    let mut total_tensor_bytes: u64 = 0;
    let mut ranges: Vec<(u64, u64, &str)> = Vec::with_capacity(gguf.tensors().len());
    let mut seen_tensors: HashSet<&str> = HashSet::with_capacity(gguf.tensors().len());

    for info in gguf.tensors() {
        if !seen_tensors.insert(info.name.as_str()) {
            issues.push(VerifyIssue::DuplicateTensor {
                name: info.name.clone(),
            });
        }
        if alignment != 0 && !info.offset.is_multiple_of(align_u64) {
            issues.push(VerifyIssue::MisalignedTensor {
                name: info.name.clone(),
                offset: info.offset,
                alignment,
            });
        }

        let byte_size = match info.byte_size() {
            Ok(size) => size,
            Err(GgufError::TensorBlockAlignment {
                name,
                elements,
                block_elems,
                ggml_type,
            }) => {
                issues.push(VerifyIssue::BlockAlignment {
                    name,
                    elements,
                    block_elems,
                    ggml_type,
                });
                continue;
            }
            Err(GgufError::InvalidTensorDimensions { name, reason }) => {
                issues.push(VerifyIssue::InvalidElements { name, reason });
                continue;
            }
            Err(err) => {
                issues.push(VerifyIssue::Overflow {
                    name: info.name.clone(),
                    detail: err.to_string(),
                });
                continue;
            }
        };

        let Some(abs_start) = data_start.checked_add(info.offset) else {
            issues.push(VerifyIssue::Overflow {
                name: info.name.clone(),
                detail: format!(
                    "data_start ({data_start}) + offset ({}) overflows u64",
                    info.offset
                ),
            });
            continue;
        };
        let Some(abs_end) = abs_start.checked_add(byte_size) else {
            issues.push(VerifyIssue::Overflow {
                name: info.name.clone(),
                detail: format!("abs_start ({abs_start}) + byte_size ({byte_size}) overflows u64"),
            });
            continue;
        };

        if abs_end > file_len {
            issues.push(VerifyIssue::OutOfBounds {
                name: info.name.clone(),
                start: abs_start,
                end: abs_end,
                file_len,
            });
        }

        total_tensor_bytes = total_tensor_bytes.saturating_add(byte_size);
        ranges.push((abs_start, abs_end, info.name.as_str()));
    }

    ranges.sort_by_key(|&(start, end, _)| (start, end));

    let mut max_span: Option<(u64, u64, &str)> = None;
    for (start, end, name) in ranges {
        if let Some((prev_start, prev_end, prev_name)) = max_span {
            if start < prev_end {
                issues.push(VerifyIssue::Overlap {
                    first: prev_name.to_string(),
                    first_start: prev_start,
                    first_end: prev_end,
                    second: name.to_string(),
                    second_start: start,
                    second_end: end,
                });
            }
            if end > prev_end {
                max_span = Some((start, end, name));
            }
        } else {
            max_span = Some((start, end, name));
        }
    }

    let ok = issues.is_empty();
    VerifyReport {
        path: None,
        version: gguf.header().version,
        file_len,
        alignment,
        tensor_data_start: data_start,
        tensor_count: gguf.tensors().len(),
        total_tensor_bytes,
        sha256: None,
        ok,
        issues,
    }
}

/// Streams a regular file in fixed-size chunks through SHA-256 and returns the lowercase hex digest.
pub fn compute_file_sha256(path: impl AsRef<Path>) -> Result<String> {
    let path_ref = path.as_ref();
    // Check `stat(2)` before `open(2)` so FIFOs do not block indefinitely in `File::open`
    // and infinite character devices such as `/dev/zero` cannot hang the read loop.
    let pre_meta = std::fs::metadata(path_ref)?;
    if !pre_meta.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "SHA-256 target path is not a regular file",
        )
        .into());
    }
    let file = File::open(path_ref)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "SHA-256 target path is not a regular file",
        )
        .into());
    }
    let mut reader = BufReader::new(file);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; SHA256_BUF_SIZE];
    loop {
        let n = match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err.into()),
        };
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Opens `path`, verifies structural integrity, and optionally computes a streaming SHA-256 hash.
pub fn verify_gguf(path: impl AsRef<Path>, compute_sha256: bool) -> Result<VerifyReport> {
    let path_ref = path.as_ref();
    let gguf = GgufFile::open(path_ref)?;
    let mut report = verify_gguf_file(&gguf);
    report.path = Some(path_ref.display().to_string());
    if compute_sha256 {
        report.sha256 = Some(compute_file_sha256(path_ref)?);
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{align_up, GgmlType, GGUF_MAGIC};
    use tempfile::tempdir;

    fn write_string(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_with_tensors(
        tensors: &[(&str, &[u64], GgmlType, u64)],
        payload_len: usize,
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        for &(name, dims, ty, offset) in tensors {
            write_string(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&(ty as u32).to_le_bytes());
            buf.extend_from_slice(&offset.to_le_bytes());
        }

        let start = align_up(buf.len(), 32).unwrap();
        buf.resize(start + payload_len, 0);
        buf
    }

    #[test]
    fn verifies_clean_file_and_sha256_streaming() {
        let raw = build_with_tensors(
            &[
                ("a", &[8], GgmlType::F32, 0),
                ("b", &[8], GgmlType::F32, 32),
            ],
            64,
        );
        let dir = tempdir().unwrap();
        let path = dir.path().join("clean.gguf");
        std::fs::write(&path, &raw).unwrap();

        let expected = hex::encode(Sha256::digest(&raw));
        let report = verify_gguf(&path, true).unwrap();
        assert!(report.ok);
        assert!(report.issues.is_empty());
        assert_eq!(report.total_tensor_bytes, 64);
        assert_eq!(report.sha256.as_deref(), Some(expected.as_str()));
        assert!(report.to_string().contains("Verify: OK"));
        assert!(report.to_string().contains(&expected));
    }

    #[test]
    fn detects_overlap_nested_overlap_misaligned_oob_and_bad_block() {
        // Nested overlap: a covers [0, 128), b covers [32, 64), c covers [64, 96)
        let nested = build_with_tensors(
            &[
                ("a", &[32], GgmlType::F32, 0),
                ("b", &[8], GgmlType::F32, 32),
                ("c", &[8], GgmlType::F32, 64),
            ],
            128,
        );
        let report = verify_gguf_file(&GgufFile::from_bytes(nested).unwrap());
        assert!(!report.ok);
        let overlap_count = report
            .issues
            .iter()
            .filter(|i| matches!(i, VerifyIssue::Overlap { .. }))
            .count();
        assert_eq!(overlap_count, 2);

        // Misaligned + out of bounds + non-divisible block count
        let multi = build_with_tensors(
            &[
                ("misaligned", &[4], GgmlType::F32, 4),
                ("bad_block", &[30], GgmlType::Q4_0, 32),
                ("oob", &[16], GgmlType::F32, 64),
            ],
            80,
        );
        let report = verify_gguf_file(&GgufFile::from_bytes(multi).unwrap());
        assert!(!report.ok);
        assert!(report.issues.iter().any(
            |i| matches!(i, VerifyIssue::MisalignedTensor { name, .. } if name == "misaligned")
        ));
        assert!(report
            .issues
            .iter()
            .any(|i| matches!(i, VerifyIssue::BlockAlignment { name, .. } if name == "bad_block")));
        assert!(report
            .issues
            .iter()
            .any(|i| matches!(i, VerifyIssue::OutOfBounds { name, .. } if name == "oob")));
    }

    #[test]
    fn detects_multidim_row_width_not_divisible_by_block_size() {
        // 2D Q4_0 tensor [16, 2] has 32 total elements (divisible by 32), but dims[0] = 16
        // is NOT divisible by Q4_0 block_elems (32), violating GGML row quantization layout.
        let raw = build_with_tensors(&[("bad_row_q4", &[16, 2], GgmlType::Q4_0, 0)], 18);
        let gguf = GgufFile::from_bytes(raw).unwrap();
        assert!(matches!(
            gguf.tensor_data_by_name("bad_row_q4"),
            Err(GgufError::TensorBlockAlignment {
                ref name,
                elements: 16,
                block_elems: 32,
                ..
            }) if name == "bad_row_q4"
        ));
        let report = verify_gguf_file(&gguf);
        assert!(!report.ok);
        assert_eq!(
            report.total_tensor_bytes, 0,
            "invalid tensor must not contribute bogus bytes to total_tensor_bytes"
        );
        assert!(report.issues.iter().any(|i| {
            matches!(
                i,
                VerifyIssue::BlockAlignment {
                    name,
                    elements: 16,
                    block_elems: 32,
                    ..
                } if name == "bad_row_q4"
            )
        }));
    }

    #[test]
    fn detects_duplicate_metadata_keys_and_duplicate_tensor_names() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes()); // 2 tensors with same name
        buf.extend_from_slice(&2u64.to_le_bytes()); // 2 KVs with same key

        for val in ["first", "second"] {
            write_string(&mut buf, "general.name");
            buf.extend_from_slice(&8u32.to_le_bytes());
            write_string(&mut buf, val);
        }
        for offset in [0u64, 32u64] {
            write_string(&mut buf, "dup.weight");
            buf.extend_from_slice(&1u32.to_le_bytes());
            buf.extend_from_slice(&8u64.to_le_bytes());
            buf.extend_from_slice(&(GgmlType::F32 as u32).to_le_bytes());
            buf.extend_from_slice(&offset.to_le_bytes());
        }
        let start = align_up(buf.len(), 32).unwrap();
        buf.resize(start + 64, 0);

        let report = verify_gguf_file(&GgufFile::from_bytes(buf).unwrap());
        assert!(!report.ok);
        assert!(report.issues.iter().any(|i| {
            matches!(i, VerifyIssue::DuplicateMetadataKey { key } if key == "general.name")
        }));
        assert!(report
            .issues
            .iter()
            .any(|i| matches!(i, VerifyIssue::DuplicateTensor { name } if name == "dup.weight")));
    }
}
