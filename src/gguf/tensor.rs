//! GGML tensor quantization types and GGUF `TensorInfo` directory parser.

use std::fmt;

use serde::Serialize;

use crate::error::{GgufError, Result};
use crate::gguf::header::ByteCursor;

/// Maximum supported tensor rank in GGUF tensor info entries.
pub const MAX_TENSOR_DIMS: u32 = 8;

/// GGML tensor data / quantization format identifiers.
///
/// Variant names follow the exact GGML / `SPEC.md` naming convention.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[repr(u32)]
pub enum GgmlType {
    /// 32-bit IEEE 754 float (`1` elem / `4` bytes).
    F32 = 0,
    /// 16-bit IEEE 754 float (`1` elem / `2` bytes).
    F16 = 1,
    /// 4-bit quantization (`32` elems / `18` bytes).
    Q4_0 = 2,
    /// 4-bit quantization with min (`32` elems / `20` bytes).
    Q4_1 = 3,
    /// 5-bit quantization (`32` elems / `22` bytes).
    Q5_0 = 6,
    /// 5-bit quantization with min (`32` elems / `24` bytes).
    Q5_1 = 7,
    /// 8-bit quantization (`32` elems / `34` bytes).
    Q8_0 = 8,
    /// 8-bit quantization with sum (`32` elems / `36` bytes).
    Q8_1 = 9,
    /// 2-bit K-quant (`256` elems / `84` bytes).
    Q2_K = 10,
    /// 3-bit K-quant (`256` elems / `110` bytes).
    Q3_K = 11,
    /// 4-bit K-quant (`256` elems / `144` bytes).
    Q4_K = 12,
    /// 5-bit K-quant (`256` elems / `176` bytes).
    Q5_K = 13,
    /// 6-bit K-quant (`256` elems / `210` bytes).
    Q6_K = 14,
    /// 8-bit K-quant (`256` elems / `292` bytes).
    Q8_K = 15,
    /// 2-bit importance-matrix quant XXS (`256` elems / `66` bytes).
    IQ2_XXS = 16,
    /// 2-bit importance-matrix quant XS (`256` elems / `74` bytes).
    IQ2_XS = 17,
    /// 3-bit importance-matrix quant XXS (`256` elems / `98` bytes).
    IQ3_XXS = 18,
    /// 1.5-bit importance-matrix quant S (`256` elems / `50` bytes).
    IQ1_S = 19,
    /// 4-bit non-linear importance-matrix quant (`32` elems / `18` bytes).
    IQ4_NL = 20,
    /// 3-bit importance-matrix quant S (`256` elems / `110` bytes).
    IQ3_S = 21,
    /// 2-bit importance-matrix quant S (`256` elems / `82` bytes).
    IQ2_S = 22,
    /// 4-bit importance-matrix quant XS (`256` elems / `136` bytes).
    IQ4_XS = 23,
    /// Signed 8-bit integer (`1` elem / `1` byte).
    I8 = 24,
    /// Signed 16-bit integer (`1` elem / `2` bytes).
    I16 = 25,
    /// Signed 32-bit integer (`1` elem / `4` bytes).
    I32 = 26,
    /// Signed 64-bit integer (`1` elem / `8` bytes).
    I64 = 27,
    /// 64-bit IEEE 754 float (`1` elem / `8` bytes).
    F64 = 28,
    /// 1.75-bit importance-matrix quant M (`256` elems / `56` bytes).
    IQ1_M = 29,
    /// Brain float16 (`1` elem / `2` bytes).
    BF16 = 30,
}

impl GgmlType {
    /// Returns `(block_elems, block_bytes)` matching llama.cpp / GGML definitions.
    pub const fn block_info(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 => (1, 2),
            Self::Q4_0 => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q8_1 => (32, 36),
            Self::Q2_K => (256, 84),
            Self::Q3_K => (256, 110),
            Self::Q4_K => (256, 144),
            Self::Q5_K => (256, 176),
            Self::Q6_K => (256, 210),
            Self::Q8_K => (256, 292),
            Self::IQ2_XXS => (256, 66),
            Self::IQ2_XS => (256, 74),
            Self::IQ3_XXS => (256, 98),
            Self::IQ1_S => (256, 50),
            Self::IQ4_NL => (32, 18),
            Self::IQ3_S => (256, 110),
            Self::IQ2_S => (256, 82),
            Self::IQ4_XS => (256, 136),
            Self::I8 => (1, 1),
            Self::I16 => (1, 2),
            Self::I32 => (1, 4),
            Self::I64 => (1, 8),
            Self::F64 => (1, 8),
            Self::IQ1_M => (256, 56),
            Self::BF16 => (1, 2),
        }
    }

    /// Number of logical elements stored per quantization block.
    pub const fn block_elems(self) -> usize {
        self.block_info().0
    }

    /// Encoded size in bytes of a single quantization block.
    pub const fn block_bytes(self) -> usize {
        self.block_info().1
    }

    /// Canonical GGML type label.
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2_K => "Q2_K",
            Self::Q3_K => "Q3_K",
            Self::Q4_K => "Q4_K",
            Self::Q5_K => "Q5_K",
            Self::Q6_K => "Q6_K",
            Self::Q8_K => "Q8_K",
            Self::IQ2_XXS => "IQ2_XXS",
            Self::IQ2_XS => "IQ2_XS",
            Self::IQ3_XXS => "IQ3_XXS",
            Self::IQ1_S => "IQ1_S",
            Self::IQ4_NL => "IQ4_NL",
            Self::IQ3_S => "IQ3_S",
            Self::IQ2_S => "IQ2_S",
            Self::IQ4_XS => "IQ4_XS",
            Self::I8 => "I8",
            Self::I16 => "I16",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::F64 => "F64",
            Self::IQ1_M => "IQ1_M",
            Self::BF16 => "BF16",
        }
    }
}

impl fmt::Display for GgmlType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl TryFrom<u32> for GgmlType {
    type Error = GgufError;

    fn try_from(value: u32) -> Result<Self> {
        match value {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            9 => Ok(Self::Q8_1),
            10 => Ok(Self::Q2_K),
            11 => Ok(Self::Q3_K),
            12 => Ok(Self::Q4_K),
            13 => Ok(Self::Q5_K),
            14 => Ok(Self::Q6_K),
            15 => Ok(Self::Q8_K),
            16 => Ok(Self::IQ2_XXS),
            17 => Ok(Self::IQ2_XS),
            18 => Ok(Self::IQ3_XXS),
            19 => Ok(Self::IQ1_S),
            20 => Ok(Self::IQ4_NL),
            21 => Ok(Self::IQ3_S),
            22 => Ok(Self::IQ2_S),
            23 => Ok(Self::IQ4_XS),
            24 => Ok(Self::I8),
            25 => Ok(Self::I16),
            26 => Ok(Self::I32),
            27 => Ok(Self::I64),
            28 => Ok(Self::F64),
            29 => Ok(Self::IQ1_M),
            30 => Ok(Self::BF16),
            other => Err(GgufError::UnknownGgmlType(other)),
        }
    }
}

/// Directory entry describing one tensor inside a GGUF file.
///
/// GGML stores dimensions inner-most first: `dims[0]` is `ne0` (row width /
/// input features for a weight matrix `[out_dim, in_dim]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TensorInfo {
    /// Unique tensor name (e.g. `blk.0.attn_q.weight`).
    pub name: String,
    /// Dimension sizes in GGML order (`dims[0]` is inner-most `ne0`).
    pub dims: Vec<u64>,
    /// Quantization / storage format.
    pub ggml_type: GgmlType,
    /// Byte offset relative to `tensor_data_start`.
    pub offset: u64,
}

impl TensorInfo {
    /// Parses one `TensorInfo` entry from `cursor`.
    pub(crate) fn parse_cursor(cursor: &mut ByteCursor<'_>) -> Result<Self> {
        let name = cursor.read_gguf_string()?;
        let n_dims = cursor.read_u32()?;
        if n_dims == 0 || n_dims > MAX_TENSOR_DIMS {
            return Err(GgufError::InvalidTensorDimensions {
                name,
                reason: format!("n_dims={n_dims} outside allowed range 1..={MAX_TENSOR_DIMS}"),
            });
        }

        let dims_count = n_dims as usize;
        let dims_bytes = dims_count.checked_mul(8).ok_or_else(|| {
            GgufError::BoundsOverflow(format!("dimension byte length overflow for '{name}'"))
        })?;
        let remaining = cursor.remaining();
        if dims_bytes > remaining {
            return Err(GgufError::UnexpectedEof {
                offset: cursor.pos(),
                needed: dims_bytes,
                remaining,
            });
        }

        let mut dims = Vec::with_capacity(dims_count);
        let mut product: u64 = 1;
        for idx in 0..dims_count {
            let dim = cursor.read_u64()?;
            if dim == 0 {
                return Err(GgufError::InvalidTensorDimensions {
                    name,
                    reason: format!("dims[{idx}] is 0"),
                });
            }
            product = product.checked_mul(dim).ok_or_else(|| {
                GgufError::BoundsOverflow(format!(
                    "tensor '{name}' element count overflows u64 at dims[{idx}]={dim}"
                ))
            })?;
            dims.push(dim);
        }

        let ggml_type = GgmlType::try_from(cursor.read_u32()?)?;
        let offset = cursor.read_u64()?;

        Ok(Self {
            name,
            dims,
            ggml_type,
            offset,
        })
    }

    /// Number of dimensions (rank) of the tensor.
    pub fn n_dims(&self) -> usize {
        self.dims.len()
    }

    /// Total number of logical elements across all dimensions, checked for overflow.
    pub fn num_elements(&self) -> Result<u64> {
        if self.dims.is_empty() {
            return Err(GgufError::InvalidTensorDimensions {
                name: self.name.clone(),
                reason: "tensor has no dimensions".to_string(),
            });
        }
        let mut total: u64 = 1;
        for (idx, &dim) in self.dims.iter().enumerate() {
            if dim == 0 {
                return Err(GgufError::InvalidTensorDimensions {
                    name: self.name.clone(),
                    reason: format!("dims[{idx}] is 0"),
                });
            }
            total = total.checked_mul(dim).ok_or_else(|| {
                GgufError::BoundsOverflow(format!(
                    "tensor '{}' element count overflows u64",
                    self.name
                ))
            })?;
        }
        Ok(total)
    }

    /// Exact encoded byte size of this tensor's payload.
    ///
    /// Enforces GGML's row-quantization invariant that the inner-most dimension
    /// (`dims[0]` / `ne0`) must be divisible by `ggml_type.block_elems()` (which
    /// also guarantees the total element count is divisible by `block_elems`).
    /// Returns [`GgufError::TensorBlockAlignment`] otherwise.
    pub fn byte_size(&self) -> Result<u64> {
        let elements = self.num_elements()?;
        let (block_elems, block_bytes) = self.ggml_type.block_info();
        let block_elems_u64 = block_elems as u64;
        let ne0 = self
            .dims
            .first()
            .copied()
            .ok_or_else(|| GgufError::InvalidTensorDimensions {
                name: self.name.clone(),
                reason: "tensor has no dimensions".to_string(),
            })?;
        if !ne0.is_multiple_of(block_elems_u64) {
            return Err(GgufError::TensorBlockAlignment {
                name: self.name.clone(),
                elements: ne0,
                block_elems,
                ggml_type: self.ggml_type.to_string(),
            });
        }
        let n_blocks = elements / block_elems_u64;
        n_blocks.checked_mul(block_bytes as u64).ok_or_else(|| {
            GgufError::BoundsOverflow(format!(
                "tensor '{}' byte size overflows u64 ({n_blocks} blocks x {block_bytes} bytes)",
                self.name
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_tensor_entry(name: &str, dims: &[u64], ggml_type: u32, offset: u64) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
        buf.extend_from_slice(name.as_bytes());
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&ggml_type.to_le_bytes());
        buf.extend_from_slice(&offset.to_le_bytes());
        buf
    }

    #[test]
    fn verifies_all_ggml_type_ids_and_block_sizes() {
        let expected = [
            (0, GgmlType::F32, 1, 4),
            (1, GgmlType::F16, 1, 2),
            (2, GgmlType::Q4_0, 32, 18),
            (3, GgmlType::Q4_1, 32, 20),
            (6, GgmlType::Q5_0, 32, 22),
            (7, GgmlType::Q5_1, 32, 24),
            (8, GgmlType::Q8_0, 32, 34),
            (9, GgmlType::Q8_1, 32, 36),
            (10, GgmlType::Q2_K, 256, 84),
            (11, GgmlType::Q3_K, 256, 110),
            (12, GgmlType::Q4_K, 256, 144),
            (13, GgmlType::Q5_K, 256, 176),
            (14, GgmlType::Q6_K, 256, 210),
            (15, GgmlType::Q8_K, 256, 292),
            (16, GgmlType::IQ2_XXS, 256, 66),
            (17, GgmlType::IQ2_XS, 256, 74),
            (18, GgmlType::IQ3_XXS, 256, 98),
            (19, GgmlType::IQ1_S, 256, 50),
            (20, GgmlType::IQ4_NL, 32, 18),
            (21, GgmlType::IQ3_S, 256, 110),
            (22, GgmlType::IQ2_S, 256, 82),
            (23, GgmlType::IQ4_XS, 256, 136),
            (24, GgmlType::I8, 1, 1),
            (25, GgmlType::I16, 1, 2),
            (26, GgmlType::I32, 1, 4),
            (27, GgmlType::I64, 1, 8),
            (28, GgmlType::F64, 1, 8),
            (29, GgmlType::IQ1_M, 256, 56),
            (30, GgmlType::BF16, 1, 2),
        ];
        for (id, ty, elems, bytes) in expected {
            assert_eq!(GgmlType::try_from(id).unwrap(), ty);
            assert_eq!(ty.block_elems(), elems);
            assert_eq!(ty.block_bytes(), bytes);
            assert_eq!(ty.block_info(), (elems, bytes));
            assert_eq!(ty.to_string(), ty.name());
        }
        for unknown in [4_u32, 5, 31, 999] {
            assert!(matches!(
                GgmlType::try_from(unknown),
                Err(GgufError::UnknownGgmlType(v)) if v == unknown
            ));
        }
    }

    #[test]
    fn parses_tensor_info_and_computes_exact_byte_sizes() {
        // dims[0] = ne0 = 256 (inner-most), dims[1] = 64
        let raw = encode_tensor_entry("blk.0.attn_q.weight", &[256, 64], 12, 128);
        let mut cursor = ByteCursor::new(&raw);
        let info = TensorInfo::parse_cursor(&mut cursor).unwrap();
        assert_eq!(cursor.remaining(), 0);
        assert_eq!(info.name, "blk.0.attn_q.weight");
        assert_eq!(info.dims, vec![256, 64]);
        assert_eq!(info.n_dims(), 2);
        assert_eq!(info.ggml_type, GgmlType::Q4_K);
        assert_eq!(info.offset, 128);
        assert_eq!(info.num_elements().unwrap(), 16_384);
        assert_eq!(info.byte_size().unwrap(), 64 * 144);

        let check_size = |ty: GgmlType, dims: Vec<u64>, expected: u64| {
            let t = TensorInfo {
                name: "t".to_string(),
                dims,
                ggml_type: ty,
                offset: 0,
            };
            assert_eq!(t.byte_size().unwrap(), expected);
        };
        check_size(GgmlType::F32, vec![64], 256);
        check_size(GgmlType::F16, vec![64], 128);
        check_size(GgmlType::BF16, vec![64], 128);
        check_size(GgmlType::Q8_0, vec![64], 68);
        check_size(GgmlType::Q4_0, vec![64], 36);
        check_size(GgmlType::Q4_K, vec![512], 288);
    }

    #[test]
    fn rejects_invalid_dims_overflow_and_non_divisible_block_size() {
        let zero_rank = encode_tensor_entry("t", &[], 0, 0);
        let mut cursor = ByteCursor::new(&zero_rank);
        assert!(matches!(
            TensorInfo::parse_cursor(&mut cursor),
            Err(GgufError::InvalidTensorDimensions { .. })
        ));

        let mut too_high_rank = Vec::new();
        too_high_rank.extend_from_slice(&1u64.to_le_bytes());
        too_high_rank.push(b't');
        too_high_rank.extend_from_slice(&(MAX_TENSOR_DIMS + 1).to_le_bytes());
        let mut cursor = ByteCursor::new(&too_high_rank);
        assert!(matches!(
            TensorInfo::parse_cursor(&mut cursor),
            Err(GgufError::InvalidTensorDimensions { .. })
        ));

        let zero_dim = encode_tensor_entry("t", &[32, 0], 0, 0);
        let mut cursor = ByteCursor::new(&zero_dim);
        assert!(matches!(
            TensorInfo::parse_cursor(&mut cursor),
            Err(GgufError::InvalidTensorDimensions { .. })
        ));

        let overflow_dims = encode_tensor_entry("t", &[u64::MAX, 2], 0, 0);
        let mut cursor = ByteCursor::new(&overflow_dims);
        assert!(matches!(
            TensorInfo::parse_cursor(&mut cursor),
            Err(GgufError::BoundsOverflow(_))
        ));

        let bad_block = TensorInfo {
            name: "bad_q4".to_string(),
            dims: vec![30],
            ggml_type: GgmlType::Q4_0,
            offset: 0,
        };
        assert!(matches!(
            bad_block.byte_size(),
            Err(GgufError::TensorBlockAlignment {
                elements: 30,
                block_elems: 32,
                ..
            })
        ));

        // 2D quantized tensor whose total element count (16 * 2 = 32) is divisible by 32
        // but whose inner-most row width dims[0] = 16 is NOT divisible by block_elems (32).
        let bad_2d_row = TensorInfo {
            name: "bad_2d_q4".to_string(),
            dims: vec![16, 2],
            ggml_type: GgmlType::Q4_0,
            offset: 0,
        };
        assert!(matches!(
            bad_2d_row.byte_size(),
            Err(GgufError::TensorBlockAlignment {
                ref name,
                elements: 16,
                block_elems: 32,
                ..
            }) if name == "bad_2d_q4"
        ));
    }
}
