//! Bounds-checked GGUF metadata key-value value types and recursive parser.

use std::fmt;

use serde::Serialize;

use crate::error::{GgufError, Result};
use crate::gguf::header::ByteCursor;

/// Maximum allowed nesting depth for recursive GGUF `ARRAY` values.
pub const MAX_ARRAY_DEPTH: usize = 16;

/// Maximum upfront pre-allocation for untrusted GGUF `ARRAY` vectors.
///
/// Exact byte-bound checks still reject impossible counts before parsing; capping initial
/// `with_capacity` prevents multi-GB speculative allocations on large corrupt files whose
/// array elements fail validation early.
const MAX_ARRAY_PREALLOC: usize = 4096;

/// GGUF metadata value type identifiers (`0..=12`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[repr(u32)]
pub enum GgufValueType {
    /// Unsigned 8-bit integer (`0`).
    Uint8 = 0,
    /// Signed 8-bit integer (`1`).
    Int8 = 1,
    /// Unsigned 16-bit integer (`2`).
    Uint16 = 2,
    /// Signed 16-bit integer (`3`).
    Int16 = 3,
    /// Unsigned 32-bit integer (`4`).
    Uint32 = 4,
    /// Signed 32-bit integer (`5`).
    Int32 = 5,
    /// IEEE 754 32-bit float (`6`).
    Float32 = 6,
    /// Boolean encoded strictly as `0` or `1` (`7`).
    Bool = 7,
    /// Length-prefixed UTF-8 string (`8`).
    String = 8,
    /// Typed, length-prefixed recursive array (`9`).
    Array = 9,
    /// Unsigned 64-bit integer (`10`).
    Uint64 = 10,
    /// Signed 64-bit integer (`11`).
    Int64 = 11,
    /// IEEE 754 64-bit float (`12`).
    Float64 = 12,
}

impl GgufValueType {
    /// Minimum encoded byte size of one value of this type on disk.
    pub const fn min_encoded_size(self) -> usize {
        match self {
            Self::Uint8 | Self::Int8 | Self::Bool => 1,
            Self::Uint16 | Self::Int16 => 2,
            Self::Uint32 | Self::Int32 | Self::Float32 => 4,
            Self::Uint64 | Self::Int64 | Self::Float64 | Self::String => 8,
            Self::Array => 12, // elem_type (4) + count (8)
        }
    }

    /// Canonical display name matching GGUF specification terminology.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Uint8 => "UINT8",
            Self::Int8 => "INT8",
            Self::Uint16 => "UINT16",
            Self::Int16 => "INT16",
            Self::Uint32 => "UINT32",
            Self::Int32 => "INT32",
            Self::Float32 => "FLOAT32",
            Self::Bool => "BOOL",
            Self::String => "STRING",
            Self::Array => "ARRAY",
            Self::Uint64 => "UINT64",
            Self::Int64 => "INT64",
            Self::Float64 => "FLOAT64",
        }
    }
}

impl fmt::Display for GgufValueType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl TryFrom<u32> for GgufValueType {
    type Error = GgufError;

    fn try_from(value: u32) -> Result<Self> {
        match value {
            0 => Ok(Self::Uint8),
            1 => Ok(Self::Int8),
            2 => Ok(Self::Uint16),
            3 => Ok(Self::Int16),
            4 => Ok(Self::Uint32),
            5 => Ok(Self::Int32),
            6 => Ok(Self::Float32),
            7 => Ok(Self::Bool),
            8 => Ok(Self::String),
            9 => Ok(Self::Array),
            10 => Ok(Self::Uint64),
            11 => Ok(Self::Int64),
            12 => Ok(Self::Float64),
            other => Err(GgufError::UnknownValueType(other)),
        }
    }
}

/// Typed GGUF metadata value covering all 13 value types.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum GgufValue {
    /// Unsigned 8-bit integer.
    Uint8(u8),
    /// Signed 8-bit integer.
    Int8(i8),
    /// Unsigned 16-bit integer.
    Uint16(u16),
    /// Signed 16-bit integer.
    Int16(i16),
    /// Unsigned 32-bit integer.
    Uint32(u32),
    /// Signed 32-bit integer.
    Int32(i32),
    /// IEEE 754 32-bit float.
    Float32(f32),
    /// Boolean value validated as `0` or `1`.
    Bool(bool),
    /// UTF-8 string value.
    String(String),
    /// Homogeneous typed array (recursive arrays bounded by [`MAX_ARRAY_DEPTH`]).
    Array(Vec<GgufValue>),
    /// Unsigned 64-bit integer.
    Uint64(u64),
    /// Signed 64-bit integer.
    Int64(i64),
    /// IEEE 754 64-bit float.
    Float64(f64),
}

impl GgufValue {
    /// Parses a value of `value_type` from `cursor` with recursion depth tracking.
    pub(crate) fn parse_cursor(
        cursor: &mut ByteCursor<'_>,
        value_type: GgufValueType,
        depth: usize,
    ) -> Result<Self> {
        match value_type {
            GgufValueType::Uint8 => Ok(Self::Uint8(cursor.read_u8()?)),
            GgufValueType::Int8 => Ok(Self::Int8(cursor.read_i8()?)),
            GgufValueType::Uint16 => Ok(Self::Uint16(cursor.read_u16()?)),
            GgufValueType::Int16 => Ok(Self::Int16(cursor.read_i16()?)),
            GgufValueType::Uint32 => Ok(Self::Uint32(cursor.read_u32()?)),
            GgufValueType::Int32 => Ok(Self::Int32(cursor.read_i32()?)),
            GgufValueType::Float32 => Ok(Self::Float32(cursor.read_f32()?)),
            GgufValueType::Bool => match cursor.read_u8()? {
                0 => Ok(Self::Bool(false)),
                1 => Ok(Self::Bool(true)),
                other => Err(GgufError::InvalidBool(other)),
            },
            GgufValueType::String => Ok(Self::String(cursor.read_gguf_string()?)),
            GgufValueType::Array => {
                if depth >= MAX_ARRAY_DEPTH {
                    return Err(GgufError::RecursionLimitExceeded(MAX_ARRAY_DEPTH));
                }
                let elem_type = GgufValueType::try_from(cursor.read_u32()?)?;
                let count_u64 = cursor.read_u64()?;
                let count = usize::try_from(count_u64).map_err(|_| {
                    GgufError::BoundsOverflow(format!(
                        "GGUF array count {count_u64} exceeds usize::MAX"
                    ))
                })?;
                let min_bytes =
                    count
                        .checked_mul(elem_type.min_encoded_size())
                        .ok_or_else(|| {
                            GgufError::BoundsOverflow(format!(
                                "GGUF array byte size overflow for {count} x {elem_type}"
                            ))
                        })?;
                let remaining = cursor.remaining();
                if min_bytes > remaining {
                    return Err(GgufError::BoundsOverflow(format!(
                        "GGUF array claims {count} x {elem_type} (at least {min_bytes} bytes), \
                         but only {remaining} bytes remain"
                    )));
                }
                let mut items = Vec::new();
                items
                    .try_reserve(count.min(MAX_ARRAY_PREALLOC))
                    .map_err(|err| {
                        GgufError::BoundsOverflow(format!(
                            "GGUF array allocation failed for {count} x {elem_type}: {err}"
                        ))
                    })?;
                for _ in 0..count {
                    if items.len() == items.capacity() {
                        items.try_reserve(1).map_err(|err| {
                            GgufError::BoundsOverflow(format!(
                                "GGUF array allocation failed while growing to {count} x {elem_type}: {err}"
                            ))
                        })?;
                    }
                    items.push(Self::parse_cursor(cursor, elem_type, depth + 1)?);
                }
                Ok(Self::Array(items))
            }
            GgufValueType::Uint64 => Ok(Self::Uint64(cursor.read_u64()?)),
            GgufValueType::Int64 => Ok(Self::Int64(cursor.read_i64()?)),
            GgufValueType::Float64 => Ok(Self::Float64(cursor.read_f64()?)),
        }
    }

    /// Returns the corresponding [`GgufValueType`] tag.
    pub const fn value_type(&self) -> GgufValueType {
        match self {
            Self::Uint8(_) => GgufValueType::Uint8,
            Self::Int8(_) => GgufValueType::Int8,
            Self::Uint16(_) => GgufValueType::Uint16,
            Self::Int16(_) => GgufValueType::Int16,
            Self::Uint32(_) => GgufValueType::Uint32,
            Self::Int32(_) => GgufValueType::Int32,
            Self::Float32(_) => GgufValueType::Float32,
            Self::Bool(_) => GgufValueType::Bool,
            Self::String(_) => GgufValueType::String,
            Self::Array(_) => GgufValueType::Array,
            Self::Uint64(_) => GgufValueType::Uint64,
            Self::Int64(_) => GgufValueType::Int64,
            Self::Float64(_) => GgufValueType::Float64,
        }
    }

    /// Returns the value if it is `Uint8`.
    pub const fn as_u8(&self) -> Option<u8> {
        match self {
            Self::Uint8(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns the value if it is `Int8`.
    pub const fn as_i8(&self) -> Option<i8> {
        match self {
            Self::Int8(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns the value if it is `Uint16`.
    pub const fn as_u16(&self) -> Option<u16> {
        match self {
            Self::Uint16(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns the value if it is `Int16`.
    pub const fn as_i16(&self) -> Option<i16> {
        match self {
            Self::Int16(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns the value if it is `Uint32`.
    pub const fn as_u32(&self) -> Option<u32> {
        match self {
            Self::Uint32(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns the value if it is `Int32`.
    pub const fn as_i32(&self) -> Option<i32> {
        match self {
            Self::Int32(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns the value if it is `Uint64`.
    pub const fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Uint64(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns the value if it is `Int64`.
    pub const fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int64(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns the value as `usize` for unsigned integer variants (`Uint8`/`16`/`32`/`64`).
    pub fn as_usize(&self) -> Option<usize> {
        match self {
            Self::Uint8(v) => Some(*v as usize),
            Self::Uint16(v) => Some(*v as usize),
            Self::Uint32(v) => usize::try_from(*v).ok(),
            Self::Uint64(v) => usize::try_from(*v).ok(),
            _ => None,
        }
    }

    /// Returns the value if it is `Float32`.
    pub const fn as_f32(&self) -> Option<f32> {
        match self {
            Self::Float32(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns the value if it is `Float64`.
    pub const fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float64(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns the value if it is `Bool`.
    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns a borrowed string slice if this value is `String`.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Returns a borrowed slice of elements if this value is `Array`.
    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    /// Returns borrowed string slices if this value is an `Array` of `String`s.
    pub fn as_string_array(&self) -> Option<Vec<&str>> {
        let items = self.as_array()?;
        items.iter().map(GgufValue::as_str).collect()
    }

    /// Returns `f32` values if this value is an `Array` of `Float32`s.
    pub fn as_f32_array(&self) -> Option<Vec<f32>> {
        let items = self.as_array()?;
        items.iter().map(GgufValue::as_f32).collect()
    }

    /// Returns `i32` values if this value is an `Array` of `Int32`s.
    pub fn as_i32_array(&self) -> Option<Vec<i32>> {
        let items = self.as_array()?;
        items.iter().map(GgufValue::as_i32).collect()
    }

    /// Returns `u32` values if this value is an `Array` of `Uint32`s.
    pub fn as_u32_array(&self) -> Option<Vec<u32>> {
        let items = self.as_array()?;
        items.iter().map(GgufValue::as_u32).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_one(vt: GgufValueType, raw: &[u8]) -> Result<GgufValue> {
        let mut cursor = ByteCursor::new(raw);
        let value = GgufValue::parse_cursor(&mut cursor, vt, 0)?;
        assert_eq!(cursor.remaining(), 0);
        Ok(value)
    }

    #[test]
    fn parses_all_scalar_types_and_accessors() {
        assert_eq!(
            parse_one(GgufValueType::Uint8, &[42]).unwrap().as_u8(),
            Some(42)
        );
        assert_eq!(
            parse_one(GgufValueType::Int8, &(-7i8).to_le_bytes())
                .unwrap()
                .as_i8(),
            Some(-7)
        );
        assert_eq!(
            parse_one(GgufValueType::Uint16, &1024u16.to_le_bytes())
                .unwrap()
                .as_u16(),
            Some(1024)
        );
        assert_eq!(
            parse_one(GgufValueType::Int16, &(-512i16).to_le_bytes())
                .unwrap()
                .as_i16(),
            Some(-512)
        );
        assert_eq!(
            parse_one(GgufValueType::Uint32, &99_999u32.to_le_bytes())
                .unwrap()
                .as_u32(),
            Some(99_999)
        );
        assert_eq!(
            parse_one(GgufValueType::Int32, &(-12_345i32).to_le_bytes())
                .unwrap()
                .as_i32(),
            Some(-12_345)
        );
        assert_eq!(
            parse_one(GgufValueType::Float32, &3.25f32.to_le_bytes())
                .unwrap()
                .as_f32(),
            Some(3.25)
        );
        assert_eq!(
            parse_one(GgufValueType::Bool, &[0]).unwrap().as_bool(),
            Some(false)
        );
        assert_eq!(
            parse_one(GgufValueType::Bool, &[1]).unwrap().as_bool(),
            Some(true)
        );
        assert_eq!(
            parse_one(GgufValueType::Uint64, &77u64.to_le_bytes())
                .unwrap()
                .as_u64(),
            Some(77)
        );
        assert_eq!(
            parse_one(GgufValueType::Uint64, &77u64.to_le_bytes())
                .unwrap()
                .as_usize(),
            Some(77)
        );
        assert_eq!(
            parse_one(GgufValueType::Int64, &(-88i64).to_le_bytes())
                .unwrap()
                .as_i64(),
            Some(-88)
        );
        assert_eq!(
            parse_one(GgufValueType::Float64, &6.5f64.to_le_bytes())
                .unwrap()
                .as_f64(),
            Some(6.5)
        );

        let mut s = Vec::new();
        s.extend_from_slice(&5u64.to_le_bytes());
        s.extend_from_slice(b"llama");
        assert_eq!(
            parse_one(GgufValueType::String, &s).unwrap().as_str(),
            Some("llama")
        );
    }

    #[test]
    fn parses_empty_typed_and_nested_arrays() {
        // Empty array
        let mut empty = Vec::new();
        empty.extend_from_slice(&(GgufValueType::Uint32 as u32).to_le_bytes());
        empty.extend_from_slice(&0u64.to_le_bytes());
        let val = parse_one(GgufValueType::Array, &empty).unwrap();
        assert_eq!(val.as_array().unwrap().len(), 0);
        assert_eq!(val.as_u32_array(), Some(vec![]));

        // String array
        let mut str_arr = Vec::new();
        str_arr.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
        str_arr.extend_from_slice(&2u64.to_le_bytes());
        for token in ["foo", "bar"] {
            str_arr.extend_from_slice(&(token.len() as u64).to_le_bytes());
            str_arr.extend_from_slice(token.as_bytes());
        }
        assert_eq!(
            parse_one(GgufValueType::Array, &str_arr)
                .unwrap()
                .as_string_array(),
            Some(vec!["foo", "bar"])
        );

        // Float32 array
        let mut f32_arr = Vec::new();
        f32_arr.extend_from_slice(&(GgufValueType::Float32 as u32).to_le_bytes());
        f32_arr.extend_from_slice(&2u64.to_le_bytes());
        f32_arr.extend_from_slice(&1.5f32.to_le_bytes());
        f32_arr.extend_from_slice(&(-2.0f32).to_le_bytes());
        assert_eq!(
            parse_one(GgufValueType::Array, &f32_arr)
                .unwrap()
                .as_f32_array(),
            Some(vec![1.5, -2.0])
        );

        // Int32 array
        let mut i32_arr = Vec::new();
        i32_arr.extend_from_slice(&(GgufValueType::Int32 as u32).to_le_bytes());
        i32_arr.extend_from_slice(&2u64.to_le_bytes());
        i32_arr.extend_from_slice(&1i32.to_le_bytes());
        i32_arr.extend_from_slice(&6i32.to_le_bytes());
        assert_eq!(
            parse_one(GgufValueType::Array, &i32_arr)
                .unwrap()
                .as_i32_array(),
            Some(vec![1, 6])
        );

        // Nested array: [[42u8]]
        let mut nested = Vec::new();
        nested.extend_from_slice(&(GgufValueType::Array as u32).to_le_bytes());
        nested.extend_from_slice(&1u64.to_le_bytes());
        nested.extend_from_slice(&(GgufValueType::Uint8 as u32).to_le_bytes());
        nested.extend_from_slice(&1u64.to_le_bytes());
        nested.push(42);
        let parsed = parse_one(GgufValueType::Array, &nested).unwrap();
        assert_eq!(parsed.value_type(), GgufValueType::Array);
        assert_eq!(
            parsed.as_array().unwrap()[0].as_array().unwrap()[0].as_u8(),
            Some(42)
        );
    }

    #[test]
    fn rejects_invalid_bool_unknown_type_overflow_count_and_deep_nesting() {
        for bad in [2u8, 255u8] {
            let buf = [bad];
            let mut cursor = ByteCursor::new(&buf);
            assert!(matches!(
                GgufValue::parse_cursor(&mut cursor, GgufValueType::Bool, 0),
                Err(GgufError::InvalidBool(v)) if v == bad
            ));
        }

        assert!(matches!(
            GgufValueType::try_from(99),
            Err(GgufError::UnknownValueType(99))
        ));

        // u64::MAX array count must be rejected before allocating
        let mut huge = Vec::new();
        huge.extend_from_slice(&(GgufValueType::Uint8 as u32).to_le_bytes());
        huge.extend_from_slice(&u64::MAX.to_le_bytes());
        let mut cursor = ByteCursor::new(&huge);
        assert!(matches!(
            GgufValue::parse_cursor(&mut cursor, GgufValueType::Array, 0),
            Err(GgufError::BoundsOverflow(_))
        ));

        // Deeply nested array exceeding MAX_ARRAY_DEPTH
        let mut deep = Vec::new();
        for _ in 0..=(MAX_ARRAY_DEPTH + 2) {
            deep.extend_from_slice(&(GgufValueType::Array as u32).to_le_bytes());
            deep.extend_from_slice(&1u64.to_le_bytes());
        }
        deep.extend_from_slice(&(GgufValueType::Uint8 as u32).to_le_bytes());
        deep.extend_from_slice(&0u64.to_le_bytes());
        let mut cursor = ByteCursor::new(&deep);
        assert!(matches!(
            GgufValue::parse_cursor(&mut cursor, GgufValueType::Array, 0),
            Err(GgufError::RecursionLimitExceeded(MAX_ARRAY_DEPTH))
        ));
    }
}
