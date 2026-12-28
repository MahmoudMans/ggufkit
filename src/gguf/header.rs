//! GGUF v2/v3 header parser and bounds-checked little-endian byte cursor.

use serde::Serialize;

use crate::error::{GgufError, Result};

/// Expected 4-byte magic prefix at offset `0..4` of every GGUF file.
pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";

/// Exact byte length of the fixed GGUF v2/v3 file header.
pub const GGUF_HEADER_SIZE: usize = 24;

/// Bounds-checked little-endian cursor over an immutable byte slice.
#[derive(Debug, Clone)]
pub(crate) struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    pub(crate) fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    pub(crate) fn read_bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        let remaining = self.remaining();
        if len > remaining {
            return Err(GgufError::UnexpectedEof {
                offset: self.pos,
                needed: len,
                remaining,
            });
        }
        let end = self.pos.checked_add(len).ok_or_else(|| {
            GgufError::BoundsOverflow(format!("cursor offset overflow at {}", self.pos))
        })?;
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    pub(crate) fn read_array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let slice = self.read_bytes(N)?;
        let mut arr = [0u8; N];
        arr.copy_from_slice(slice);
        Ok(arr)
    }

    pub(crate) fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_array::<1>()?[0])
    }

    pub(crate) fn read_i8(&mut self) -> Result<i8> {
        Ok(i8::from_le_bytes(self.read_array::<1>()?))
    }

    pub(crate) fn read_u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.read_array::<2>()?))
    }

    pub(crate) fn read_i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.read_array::<2>()?))
    }

    pub(crate) fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_array::<4>()?))
    }

    pub(crate) fn read_i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.read_array::<4>()?))
    }

    pub(crate) fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_array::<8>()?))
    }

    pub(crate) fn read_i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.read_array::<8>()?))
    }

    pub(crate) fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.read_array::<4>()?))
    }

    pub(crate) fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.read_array::<8>()?))
    }

    /// Reads a length-prefixed UTF-8 `GgufString` (`[len: u64][utf8_bytes]`).
    ///
    /// Bounds-checks `len` against the remaining bytes and uses fallible allocation.
    pub(crate) fn read_gguf_string(&mut self) -> Result<String> {
        let len_u64 = self.read_u64()?;
        let len = usize::try_from(len_u64).map_err(|_| {
            GgufError::BoundsOverflow(format!("GGUF string length {len_u64} exceeds usize::MAX"))
        })?;
        let bytes = self.read_bytes(len)?;
        let s = std::str::from_utf8(bytes).map_err(|_| GgufError::InvalidUtf8)?;
        let mut out = String::new();
        out.try_reserve_exact(bytes.len()).map_err(|err| {
            GgufError::BoundsOverflow(format!(
                "GGUF string allocation failed ({} bytes): {err}",
                bytes.len()
            ))
        })?;
        out.push_str(s);
        Ok(out)
    }
}

/// Parsed 24-byte GGUF v2 or v3 file header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct GgufHeader {
    /// Format version (must be `2` or `3`).
    pub version: u32,
    /// Number of tensors described in the tensor info directory.
    pub tensor_count: u64,
    /// Number of metadata key-value entries following the header.
    pub metadata_kv_count: u64,
}

impl GgufHeader {
    /// Parses a GGUF header from the start of `bytes`.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let mut cursor = ByteCursor::new(bytes);
        Self::parse_cursor(&mut cursor)
    }

    pub(crate) fn parse_cursor(cursor: &mut ByteCursor<'_>) -> Result<Self> {
        if cursor.remaining() < GGUF_HEADER_SIZE {
            return Err(GgufError::UnexpectedEof {
                offset: cursor.pos(),
                needed: GGUF_HEADER_SIZE,
                remaining: cursor.remaining(),
            });
        }

        let magic = cursor.read_array::<4>()?;
        if magic != GGUF_MAGIC {
            return Err(GgufError::InvalidMagic(magic));
        }

        let version = cursor.read_u32()?;
        if version != 2 && version != 3 {
            return Err(GgufError::UnsupportedVersion(version));
        }

        let tensor_count = cursor.read_u64()?;
        let metadata_kv_count = cursor.read_u64()?;

        Ok(Self {
            version,
            tensor_count,
            metadata_kv_count,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_header(magic: [u8; 4], version: u32, tensors: u64, kvs: u64) -> Vec<u8> {
        let mut buf = Vec::with_capacity(GGUF_HEADER_SIZE);
        buf.extend_from_slice(&magic);
        buf.extend_from_slice(&version.to_le_bytes());
        buf.extend_from_slice(&tensors.to_le_bytes());
        buf.extend_from_slice(&kvs.to_le_bytes());
        buf
    }

    #[test]
    fn parses_valid_v2_and_v3_headers() {
        let v2 = encode_header(GGUF_MAGIC, 2, 12, 7);
        assert_eq!(
            GgufHeader::parse(&v2).expect("v2 header should parse"),
            GgufHeader {
                version: 2,
                tensor_count: 12,
                metadata_kv_count: 7,
            }
        );

        let v3 = encode_header(GGUF_MAGIC, 3, 256, 32);
        assert_eq!(
            GgufHeader::parse(&v3).expect("v3 header should parse"),
            GgufHeader {
                version: 3,
                tensor_count: 256,
                metadata_kv_count: 32,
            }
        );
    }

    #[test]
    fn rejects_invalid_magic_and_versions() {
        let bad_magic = encode_header(*b"NOPE", 3, 0, 0);
        assert!(matches!(
            GgufHeader::parse(&bad_magic),
            Err(GgufError::InvalidMagic(m)) if m == *b"NOPE"
        ));

        for bad_ver in [0_u32, 1, 4, u32::MAX] {
            let bytes = encode_header(GGUF_MAGIC, bad_ver, 0, 0);
            assert!(matches!(
                GgufHeader::parse(&bytes),
                Err(GgufError::UnsupportedVersion(v)) if v == bad_ver
            ));
        }
    }

    #[test]
    fn rejects_truncated_header() {
        for len in [0_usize, 3, 8, 23] {
            let bytes = vec![0u8; len];
            assert!(matches!(
                GgufHeader::parse(&bytes),
                Err(GgufError::UnexpectedEof { .. })
            ));
        }
    }

    #[test]
    fn read_gguf_string_validates_bounds_and_utf8() {
        let mut valid = Vec::new();
        valid.extend_from_slice(&5_u64.to_le_bytes());
        valid.extend_from_slice(b"hello");
        let mut cursor = ByteCursor::new(&valid);
        assert_eq!(
            cursor.read_gguf_string().expect("valid string"),
            "hello".to_string()
        );
        assert_eq!(cursor.remaining(), 0);

        let mut bad_utf8 = Vec::new();
        bad_utf8.extend_from_slice(&2_u64.to_le_bytes());
        bad_utf8.extend_from_slice(&[0xFF, 0xFE]);
        let mut cursor = ByteCursor::new(&bad_utf8);
        assert!(matches!(
            cursor.read_gguf_string(),
            Err(GgufError::InvalidUtf8)
        ));

        let mut huge = Vec::new();
        huge.extend_from_slice(&u64::MAX.to_le_bytes());
        let mut cursor = ByteCursor::new(&huge);
        assert!(matches!(
            cursor.read_gguf_string(),
            Err(GgufError::UnexpectedEof { .. } | GgufError::BoundsOverflow(_))
        ));
    }
}
