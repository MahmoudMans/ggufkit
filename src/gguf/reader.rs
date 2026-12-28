//! Zero-copy `memmap2` reader for GGUF v2/v3 files.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;

use crate::error::{GgufError, Result};
use crate::gguf::header::{ByteCursor, GgufHeader, GGUF_HEADER_SIZE};
use crate::gguf::tensor::TensorInfo;
use crate::gguf::value::{GgufValue, GgufValueType};

/// Default byte alignment for the GGUF tensor data section when `general.alignment` is absent.
pub const DEFAULT_ALIGNMENT: usize = 32;

/// Minimum encoded byte size of one metadata KV entry:
/// `8` (key length) + `4` (value type) + `1` (minimum scalar value).
const MIN_KV_ENTRY_BYTES: usize = 13;

/// Minimum encoded byte size of one tensor info entry:
/// `8` (name length) + `4` (n_dims) + `8` (at least 1 dim) + `4` (ggml_type) + `8` (offset).
const MIN_TENSOR_INFO_BYTES: usize = 32;

/// Maximum upfront collection pre-allocation when parsing untrusted GGUF directories.
///
/// Actual entry counts are still validated against remaining file bytes before parsing,
/// while capping initial `with_capacity` prevents multi-GB speculative allocations on
/// large corrupt files that fail on an early entry.
const MAX_PREALLOC_ENTRIES: usize = 4096;

/// Rounds `offset` up to the nearest multiple of `alignment`.
///
/// Rejects `alignment == 0`, non-power-of-two alignments, and arithmetic overflow.
pub fn align_up(offset: usize, alignment: usize) -> Result<usize> {
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(GgufError::InvalidAlignment(alignment));
    }
    let mask = alignment - 1;
    let rounded = offset.checked_add(mask).ok_or_else(|| {
        GgufError::BoundsOverflow(format!(
            "alignment overflow for offset={offset}, alignment={alignment}"
        ))
    })?;
    Ok(rounded & !mask)
}

enum Backing {
    Mmap(Mmap),
    Owned(Vec<u8>),
}

impl Backing {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Mmap(mmap) => mmap.as_ref(),
            Self::Owned(bytes) => bytes.as_slice(),
        }
    }
}

/// Parsed GGUF v2/v3 file with zero-copy access to tensor payloads.
pub struct GgufFile {
    backing: Backing,
    header: GgufHeader,
    metadata: Vec<(String, GgufValue)>,
    metadata_index: HashMap<String, usize>,
    tensors: Vec<TensorInfo>,
    tensor_index: HashMap<String, usize>,
    alignment: usize,
    header_end_offset: usize,
    tensor_data_start: u64,
}

impl GgufFile {
    /// Opens and memory-maps a `.gguf` file from disk without loading weights into RAM.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        // Check `stat(2)` before `open(2)` so opening a FIFO (named pipe) with no writer
        // returns an immediate error instead of blocking indefinitely inside `File::open`.
        let pre_meta = std::fs::metadata(path_ref)?;
        if !pre_meta.is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "GGUF path is not a regular file",
            )
            .into());
        }
        let file = File::open(path_ref)?;
        // Re-check `fstat(2)` on the opened descriptor to guard against TOCTOU swaps.
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "GGUF path is not a regular file",
            )
            .into());
        }
        let len = meta.len();
        if len == 0 {
            return Err(GgufError::UnexpectedEof {
                offset: 0,
                needed: GGUF_HEADER_SIZE,
                remaining: 0,
            });
        }
        // SAFETY: `file` is an open read-only regular file of non-zero length and the mapping is
        // never mutated. Callers must not truncate or overwrite the backing file while mapped.
        let mmap = unsafe { Mmap::map(&file)? };
        Self::parse_backing(Backing::Mmap(mmap))
    }

    /// Parses a GGUF file from an in-memory byte buffer (useful for unit and integration tests).
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::parse_backing(Backing::Owned(bytes))
    }

    fn parse_backing(backing: Backing) -> Result<Self> {
        let (header, metadata, metadata_index, tensors, tensor_index, alignment, header_end, start) = {
            let mut cursor = ByteCursor::new(backing.as_slice());
            let header = GgufHeader::parse_cursor(&mut cursor)?;

            let kv_count = checked_count(
                header.metadata_kv_count,
                MIN_KV_ENTRY_BYTES,
                cursor.remaining(),
                "metadata KV",
            )?;
            let kv_cap = kv_count.min(MAX_PREALLOC_ENTRIES);
            let mut metadata = Vec::new();
            metadata.try_reserve(kv_cap).map_err(|err| {
                GgufError::BoundsOverflow(format!(
                    "GGUF metadata vector allocation failed (capacity {kv_cap}): {err}"
                ))
            })?;
            let mut metadata_index = HashMap::new();
            metadata_index.try_reserve(kv_cap).map_err(|err| {
                GgufError::BoundsOverflow(format!(
                    "GGUF metadata index allocation failed (capacity {kv_cap}): {err}"
                ))
            })?;
            let mut parsed_alignment: Option<usize> = None;
            for idx in 0..kv_count {
                let key = cursor.read_gguf_string()?;
                let value_type = GgufValueType::try_from(cursor.read_u32()?)?;
                let value = GgufValue::parse_cursor(&mut cursor, value_type, 0)?;
                if key == "general.alignment" {
                    // Validate every `general.alignment` entry so a later valid duplicate
                    // cannot mask an earlier invalid alignment value or wrong metadata type.
                    parsed_alignment = Some(parse_alignment_value(&value)?);
                }
                if metadata.len() == metadata.capacity() {
                    metadata.try_reserve(1).map_err(|err| {
                        GgufError::BoundsOverflow(format!(
                            "GGUF metadata vector growth failed at entry {idx}: {err}"
                        ))
                    })?;
                }
                metadata_index.try_reserve(1).map_err(|err| {
                    GgufError::BoundsOverflow(format!(
                        "GGUF metadata index growth failed at entry {idx}: {err}"
                    ))
                })?;
                metadata_index.insert(key.clone(), idx);
                metadata.push((key, value));
            }

            let tensor_count = checked_count(
                header.tensor_count,
                MIN_TENSOR_INFO_BYTES,
                cursor.remaining(),
                "tensor info",
            )?;
            let tensor_cap = tensor_count.min(MAX_PREALLOC_ENTRIES);
            let mut tensors = Vec::new();
            tensors.try_reserve(tensor_cap).map_err(|err| {
                GgufError::BoundsOverflow(format!(
                    "GGUF tensor directory allocation failed (capacity {tensor_cap}): {err}"
                ))
            })?;
            let mut tensor_index = HashMap::new();
            tensor_index.try_reserve(tensor_cap).map_err(|err| {
                GgufError::BoundsOverflow(format!(
                    "GGUF tensor index allocation failed (capacity {tensor_cap}): {err}"
                ))
            })?;
            for idx in 0..tensor_count {
                let info = TensorInfo::parse_cursor(&mut cursor)?;
                if tensors.len() == tensors.capacity() {
                    tensors.try_reserve(1).map_err(|err| {
                        GgufError::BoundsOverflow(format!(
                            "GGUF tensor directory growth failed at entry {idx}: {err}"
                        ))
                    })?;
                }
                tensor_index.try_reserve(1).map_err(|err| {
                    GgufError::BoundsOverflow(format!(
                        "GGUF tensor index growth failed at entry {idx}: {err}"
                    ))
                })?;
                tensor_index.insert(info.name.clone(), idx);
                tensors.push(info);
            }

            let header_end_offset = cursor.pos();
            let alignment = parsed_alignment.unwrap_or(DEFAULT_ALIGNMENT);
            let tensor_data_start = align_up(header_end_offset, alignment)? as u64;

            (
                header,
                metadata,
                metadata_index,
                tensors,
                tensor_index,
                alignment,
                header_end_offset,
                tensor_data_start,
            )
        };

        Ok(Self {
            backing,
            header,
            metadata,
            metadata_index,
            tensors,
            tensor_index,
            alignment,
            header_end_offset: header_end,
            tensor_data_start: start,
        })
    }

    /// Returns the parsed GGUF header.
    pub fn header(&self) -> &GgufHeader {
        &self.header
    }

    /// Returns the effective tensor data alignment in bytes.
    pub fn alignment(&self) -> usize {
        self.alignment
    }

    /// Returns the byte offset immediately after the last tensor info entry.
    pub fn header_end_offset(&self) -> usize {
        self.header_end_offset
    }

    /// Returns the aligned byte offset where tensor payload data begins.
    pub fn tensor_data_start(&self) -> u64 {
        self.tensor_data_start
    }

    /// Returns the total file or buffer length in bytes.
    pub fn file_len(&self) -> u64 {
        self.backing.as_slice().len() as u64
    }

    /// Returns the raw underlying file bytes.
    pub fn raw_bytes(&self) -> &[u8] {
        self.backing.as_slice()
    }

    /// Returns all metadata key-value pairs in their original file order.
    pub fn metadata(&self) -> &[(String, GgufValue)] {
        &self.metadata
    }

    /// Looks up a metadata value by key in O(1) time.
    pub fn get_metadata(&self, key: &str) -> Option<&GgufValue> {
        let &idx = self.metadata_index.get(key)?;
        self.metadata.get(idx).map(|(_, v)| v)
    }

    /// Looks up a required UTF-8 string metadata entry.
    pub fn metadata_str(&self, key: &str) -> Result<&str> {
        let value = self
            .get_metadata(key)
            .ok_or_else(|| GgufError::MissingMetadata(key.to_string()))?;
        value
            .as_str()
            .ok_or_else(|| GgufError::InvalidMetadataType {
                key: key.to_string(),
                expected: "STRING",
                actual: value.value_type().to_string(),
            })
    }

    /// Looks up a required `UINT32` metadata entry.
    pub fn metadata_u32(&self, key: &str) -> Result<u32> {
        let value = self
            .get_metadata(key)
            .ok_or_else(|| GgufError::MissingMetadata(key.to_string()))?;
        value
            .as_u32()
            .ok_or_else(|| GgufError::InvalidMetadataType {
                key: key.to_string(),
                expected: "UINT32",
                actual: value.value_type().to_string(),
            })
    }

    /// Looks up a required `UINT64` metadata entry.
    pub fn metadata_u64(&self, key: &str) -> Result<u64> {
        let value = self
            .get_metadata(key)
            .ok_or_else(|| GgufError::MissingMetadata(key.to_string()))?;
        value
            .as_u64()
            .ok_or_else(|| GgufError::InvalidMetadataType {
                key: key.to_string(),
                expected: "UINT64",
                actual: value.value_type().to_string(),
            })
    }

    /// Looks up a required `FLOAT32` metadata entry.
    pub fn metadata_f32(&self, key: &str) -> Result<f32> {
        let value = self
            .get_metadata(key)
            .ok_or_else(|| GgufError::MissingMetadata(key.to_string()))?;
        value
            .as_f32()
            .ok_or_else(|| GgufError::InvalidMetadataType {
                key: key.to_string(),
                expected: "FLOAT32",
                actual: value.value_type().to_string(),
            })
    }

    /// Looks up a required `BOOL` metadata entry.
    pub fn metadata_bool(&self, key: &str) -> Result<bool> {
        let value = self
            .get_metadata(key)
            .ok_or_else(|| GgufError::MissingMetadata(key.to_string()))?;
        value
            .as_bool()
            .ok_or_else(|| GgufError::InvalidMetadataType {
                key: key.to_string(),
                expected: "BOOL",
                actual: value.value_type().to_string(),
            })
    }

    /// Returns all tensor directory entries in file order.
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    /// Looks up a tensor directory entry by exact name in O(1) time.
    pub fn tensor_by_name(&self, name: &str) -> Option<&TensorInfo> {
        let &idx = self.tensor_index.get(name)?;
        self.tensors.get(idx)
    }

    /// Returns a zero-copy byte slice for `info` directly from the underlying mmap/buffer.
    pub fn tensor_data(&self, info: &TensorInfo) -> Result<&[u8]> {
        let size = info.byte_size()?;
        let abs_start = self
            .tensor_data_start
            .checked_add(info.offset)
            .ok_or_else(|| {
                GgufError::BoundsOverflow(format!(
                    "tensor '{}' start offset overflows u64",
                    info.name
                ))
            })?;
        let abs_end = abs_start.checked_add(size).ok_or_else(|| {
            GgufError::BoundsOverflow(format!("tensor '{}' end offset overflows u64", info.name))
        })?;
        let file_len = self.file_len();
        if abs_end > file_len {
            return Err(GgufError::TensorOutOfBounds {
                name: info.name.clone(),
                start: abs_start,
                end: abs_end,
                file_len,
            });
        }

        let start_idx = usize::try_from(abs_start).map_err(|_| {
            GgufError::BoundsOverflow(format!(
                "tensor '{}' start offset {abs_start} exceeds usize::MAX",
                info.name
            ))
        })?;
        let end_idx = usize::try_from(abs_end).map_err(|_| {
            GgufError::BoundsOverflow(format!(
                "tensor '{}' end offset {abs_end} exceeds usize::MAX",
                info.name
            ))
        })?;
        Ok(&self.backing.as_slice()[start_idx..end_idx])
    }

    /// Looks up a tensor by name and returns its zero-copy payload slice.
    pub fn tensor_data_by_name(&self, name: &str) -> Result<&[u8]> {
        let info = self
            .tensor_by_name(name)
            .ok_or_else(|| GgufError::MissingTensor(name.to_string()))?;
        self.tensor_data(info)
    }
}

fn checked_count(
    count_u64: u64,
    min_item_bytes: usize,
    remaining: usize,
    label: &str,
) -> Result<usize> {
    let count = usize::try_from(count_u64).map_err(|_| {
        GgufError::BoundsOverflow(format!("GGUF {label} count {count_u64} exceeds usize::MAX"))
    })?;
    let min_bytes = count.checked_mul(min_item_bytes).ok_or_else(|| {
        GgufError::BoundsOverflow(format!("GGUF {label} directory byte count overflows usize"))
    })?;
    if min_bytes > remaining {
        return Err(GgufError::BoundsOverflow(format!(
            "GGUF {label} count {count} requires at least {min_bytes} bytes, but only {remaining} remain"
        )));
    }
    Ok(count)
}

fn parse_alignment_value(value: &GgufValue) -> Result<usize> {
    let alignment = match value {
        GgufValue::Uint8(v) => usize::from(*v),
        GgufValue::Uint16(v) => usize::from(*v),
        GgufValue::Uint32(v) => {
            usize::try_from(*v).map_err(|_| GgufError::InvalidAlignment(usize::MAX))?
        }
        GgufValue::Uint64(v) => {
            usize::try_from(*v).map_err(|_| GgufError::InvalidAlignment(usize::MAX))?
        }
        GgufValue::Int8(v) => {
            if *v < 0 {
                return Err(GgufError::InvalidAlignment(0));
            }
            *v as usize
        }
        GgufValue::Int16(v) => {
            if *v < 0 {
                return Err(GgufError::InvalidAlignment(0));
            }
            *v as usize
        }
        GgufValue::Int32(v) => {
            if *v < 0 {
                return Err(GgufError::InvalidAlignment(0));
            }
            usize::try_from(*v).map_err(|_| GgufError::InvalidAlignment(usize::MAX))?
        }
        GgufValue::Int64(v) => {
            if *v < 0 {
                return Err(GgufError::InvalidAlignment(0));
            }
            usize::try_from(*v).map_err(|_| GgufError::InvalidAlignment(usize::MAX))?
        }
        other => {
            return Err(GgufError::InvalidMetadataType {
                key: "general.alignment".to_string(),
                expected: "integer",
                actual: other.value_type().to_string(),
            });
        }
    };
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(GgufError::InvalidAlignment(alignment));
    }
    Ok(alignment)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::header::GGUF_MAGIC;
    use crate::gguf::tensor::GgmlType;

    fn write_string(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_minimal_gguf(alignment: Option<u32>, payload: &[u8]) -> Vec<u8> {
        let kv_count = if alignment.is_some() { 2u64 } else { 1u64 };
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&kv_count.to_le_bytes());

        write_string(&mut buf, "general.name");
        buf.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
        write_string(&mut buf, "tiny");

        if let Some(align) = alignment {
            write_string(&mut buf, "general.alignment");
            buf.extend_from_slice(&(GgufValueType::Uint32 as u32).to_le_bytes());
            buf.extend_from_slice(&align.to_le_bytes());
        }

        // Single tensor: [4] F32 = 16 bytes at offset 0
        write_string(&mut buf, "weight");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(&(GgmlType::F32 as u32).to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        let effective_align = alignment.unwrap_or(DEFAULT_ALIGNMENT as u32) as usize;
        let data_start = align_up(buf.len(), effective_align).unwrap();
        buf.resize(data_start, 0);
        buf.extend_from_slice(payload);
        buf
    }

    #[test]
    fn align_up_handles_valid_and_invalid_alignments() {
        assert_eq!(align_up(0, 32).unwrap(), 0);
        assert_eq!(align_up(1, 32).unwrap(), 32);
        assert_eq!(align_up(32, 32).unwrap(), 32);
        assert_eq!(align_up(33, 64).unwrap(), 64);

        assert!(matches!(
            align_up(10, 0),
            Err(GgufError::InvalidAlignment(0))
        ));
        assert!(matches!(
            align_up(10, 3),
            Err(GgufError::InvalidAlignment(3))
        ));
        assert!(matches!(
            align_up(usize::MAX, 32),
            Err(GgufError::BoundsOverflow(_))
        ));
    }

    #[test]
    fn parses_from_bytes_and_returns_zero_copy_tensor_slice() {
        let payload: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let bytes = build_minimal_gguf(Some(64), &payload);
        let file = GgufFile::from_bytes(bytes).expect("minimal gguf should parse");

        assert_eq!(file.header().version, 3);
        assert_eq!(file.alignment(), 64);
        assert_eq!(file.tensor_data_start() % 64, 0);
        assert_eq!(file.metadata_str("general.name").unwrap(), "tiny");
        assert_eq!(file.metadata_u32("general.alignment").unwrap(), 64);
        assert_eq!(file.metadata().len(), 2);
        assert_eq!(file.metadata()[0].0, "general.name");
        assert_eq!(file.metadata()[1].0, "general.alignment");

        let slice = file.tensor_data_by_name("weight").unwrap();
        assert_eq!(slice, payload.as_slice());

        // Confirm zero-copy pointer lies directly inside raw_bytes().
        let base_start = file.raw_bytes().as_ptr() as usize;
        let base_end = base_start + file.raw_bytes().len();
        let slice_start = slice.as_ptr() as usize;
        let slice_end = slice_start + slice.len();
        assert!(slice_start >= base_start && slice_end <= base_end);
        assert_eq!(slice_start - base_start, file.tensor_data_start() as usize);
    }

    #[test]
    fn rejects_invalid_alignment_and_truncated_tensor_payload() {
        let bad_zero = build_minimal_gguf(Some(1), &[]);
        // Mutate general.alignment value directly to 0 by building manually.
        let mut raw = bad_zero;
        let needle = b"general.alignment";
        let pos = raw
            .windows(needle.len())
            .position(|w| w == needle)
            .expect("needle present");
        let val_pos = pos + needle.len() + 4;
        raw[val_pos..val_pos + 4].copy_from_slice(&0u32.to_le_bytes());
        assert!(matches!(
            GgufFile::from_bytes(raw),
            Err(GgufError::InvalidAlignment(0))
        ));

        let mut raw_three = build_minimal_gguf(Some(1), &[]);
        let pos = raw_three
            .windows(needle.len())
            .position(|w| w == needle)
            .expect("needle present");
        let val_pos = pos + needle.len() + 4;
        raw_three[val_pos..val_pos + 4].copy_from_slice(&3u32.to_le_bytes());
        assert!(matches!(
            GgufFile::from_bytes(raw_three),
            Err(GgufError::InvalidAlignment(3))
        ));

        // Missing 4 bytes of tensor payload -> TensorOutOfBounds
        let short = build_minimal_gguf(None, &[0u8; 12]);
        let file = GgufFile::from_bytes(short).expect("header is valid");
        assert!(matches!(
            file.tensor_data_by_name("weight"),
            Err(GgufError::TensorOutOfBounds { .. })
        ));
    }

    #[test]
    fn extract_alignment_supports_all_gguf_integer_types_and_rejects_negatives() {
        let make_with_align_kv = |vt: GgufValueType, raw_val: &[u8]| -> Vec<u8> {
            let mut buf = Vec::new();
            buf.extend_from_slice(&GGUF_MAGIC);
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
            buf.extend_from_slice(&1u64.to_le_bytes());
            write_string(&mut buf, "general.alignment");
            buf.extend_from_slice(&(vt as u32).to_le_bytes());
            buf.extend_from_slice(raw_val);
            buf
        };

        let cases: &[(GgufValueType, &[u8], usize)] = &[
            (GgufValueType::Uint8, &[64u8], 64),
            (GgufValueType::Int8, &[64i8 as u8], 64),
            (GgufValueType::Uint16, &128u16.to_le_bytes(), 128),
            (GgufValueType::Int16, &128i16.to_le_bytes(), 128),
            (GgufValueType::Uint32, &256u32.to_le_bytes(), 256),
            (GgufValueType::Int32, &256i32.to_le_bytes(), 256),
            (GgufValueType::Uint64, &512u64.to_le_bytes(), 512),
            (GgufValueType::Int64, &512i64.to_le_bytes(), 512),
        ];
        for &(vt, raw, expected) in cases {
            let parsed = GgufFile::from_bytes(make_with_align_kv(vt, raw))
                .unwrap_or_else(|e| panic!("alignment {vt} should parse: {e}"));
            assert_eq!(parsed.alignment(), expected);
        }

        // Negative signed integer alignments must be rejected cleanly.
        let neg_cases: &[(GgufValueType, &[u8])] = &[
            (GgufValueType::Int8, &[(-32i8) as u8]),
            (GgufValueType::Int16, &(-32i16).to_le_bytes()),
            (GgufValueType::Int32, &(-32i32).to_le_bytes()),
            (GgufValueType::Int64, &(-32i64).to_le_bytes()),
        ];
        for &(vt, raw) in neg_cases {
            assert!(matches!(
                GgufFile::from_bytes(make_with_align_kv(vt, raw)),
                Err(GgufError::InvalidAlignment(0))
            ));
        }
    }
}
