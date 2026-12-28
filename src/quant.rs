//! Exact GGML quantization layouts, dequantization kernels, fused dot products,
//! and zero-copy [`QuantTensorRef`] tensor views.
//!
//! Supported inference formats:
//! - [`GgmlType::F32`] — 1 element / 4 bytes (little-endian IEEE 754 `f32`)
//! - [`GgmlType::F16`] — 1 element / 2 bytes (little-endian IEEE 754 `f16`)
//! - [`GgmlType::Q8_0`] — 32 elements / 34 bytes (`[d: f16][qs: [i8; 32]]`)
//! - [`GgmlType::Q4_0`] — 32 elements / 18 bytes (`[d: f16][qs: [u8; 16]]`, split-nibble layout)
//! - [`GgmlType::Q4_K`] — 256 elements / 144 bytes (`[d: f16][dmin: f16][scales: [u8; 12]][qs: [u8; 128]]`)

use half::f16;

use crate::error::{GgufError, Result};
use crate::gguf::{GgmlType, GgufFile, TensorInfo};

/// Block element count for `Q8_0`.
pub const QK8_0: usize = 32;
/// Encoded block byte size for `Q8_0` (`2`-byte `f16` scale + `32` `i8` quants).
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// Block element count for `Q4_0`.
pub const QK4_0: usize = 32;
/// Encoded block byte size for `Q4_0` (`2`-byte `f16` scale + `16` packed nibble bytes).
pub const Q4_0_BLOCK_BYTES: usize = 18;

/// Super-block element count for K-quant formats (`Q4_K`, etc.).
pub const QK_K: usize = 256;
/// Packed 6-bit scale/min byte count in a `Q4_K` super-block.
pub const K_SCALE_SIZE: usize = 12;
/// Encoded super-block byte size for `Q4_K` (`2 + 2 + 12 + 128 = 144` bytes).
pub const Q4_K_BLOCK_BYTES: usize = 144;

/// Internal validated quantization format tag for panic-free dispatch inside [`QuantTensorRef`].
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SupportedQuant {
    F32,
    F16,
    Q8_0,
    Q4_0,
    Q4_K,
}

impl SupportedQuant {
    fn try_from_ggml(ggml_type: GgmlType) -> Result<Self> {
        match ggml_type {
            GgmlType::F32 => Ok(Self::F32),
            GgmlType::F16 => Ok(Self::F16),
            GgmlType::Q8_0 => Ok(Self::Q8_0),
            GgmlType::Q4_0 => Ok(Self::Q4_0),
            GgmlType::Q4_K => Ok(Self::Q4_K),
            other => Err(GgufError::UnsupportedQuantType(other.to_string())),
        }
    }

    const fn ggml_type(self) -> GgmlType {
        match self {
            Self::F32 => GgmlType::F32,
            Self::F16 => GgmlType::F16,
            Self::Q8_0 => GgmlType::Q8_0,
            Self::Q4_0 => GgmlType::Q4_0,
            Self::Q4_K => GgmlType::Q4_K,
        }
    }
}

/// Returns `true` if `ggml_type` has an implemented inference dequant/dot kernel.
pub const fn is_supported_quant(ggml_type: GgmlType) -> bool {
    matches!(
        ggml_type,
        GgmlType::F32 | GgmlType::F16 | GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q4_K
    )
}

/// Computes the exact encoded byte length of one row of `ne0` elements in `ggml_type`.
///
/// Validates that `ne0` is divisible by `ggml_type.block_elems()` and checks for overflow.
pub fn row_byte_size(ggml_type: GgmlType, ne0: usize) -> Result<usize> {
    let (block_elems, block_bytes) = ggml_type.block_info();
    if !ne0.is_multiple_of(block_elems) {
        return Err(GgufError::TensorBlockAlignment {
            name: "<row>".to_string(),
            elements: ne0 as u64,
            block_elems,
            ggml_type: ggml_type.to_string(),
        });
    }
    let n_blocks = ne0 / block_elems;
    n_blocks.checked_mul(block_bytes).ok_or_else(|| {
        GgufError::BoundsOverflow(format!(
            "row byte size overflows usize ({n_blocks} blocks x {block_bytes} bytes)"
        ))
    })
}

/// Zero-copy view of a 1D or 2D quantized tensor stored in an mmap or byte slice.
///
/// Follows GGML dimension ordering:
/// - `ne0` is the inner-most dimension (row width / input features `in_dim`).
/// - `ne1` is the outer dimension (row count / output features `out_dim`; `1` for 1D tensors).
///
/// All invariants (supported quantization format, positive dimensions, row block alignment,
/// and exact byte length) are validated at construction time so inner-loop operations
/// perform zero heap allocations and cannot encounter malformed layouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantTensorRef<'a> {
    data: &'a [u8],
    format: SupportedQuant,
    ne0: usize,
    ne1: usize,
    row_bytes: usize,
}

impl<'a> QuantTensorRef<'a> {
    /// Creates a validated zero-copy quantized tensor reference over `data`.
    pub fn new(data: &'a [u8], ggml_type: GgmlType, ne0: usize, ne1: usize) -> Result<Self> {
        Self::new_named("<tensor>", data, ggml_type, ne0, ne1)
    }

    /// Creates a validated zero-copy tensor reference by looking up `name` in a [`GgufFile`].
    ///
    /// Accepts 1D (`[ne0]`, mapped to `ne1 = 1`) and 2D (`[ne0, ne1]`) tensors.
    pub fn from_gguf(file: &'a GgufFile, name: &str) -> Result<Self> {
        let info = file
            .tensor_by_name(name)
            .ok_or_else(|| GgufError::MissingTensor(name.to_string()))?;
        Self::from_tensor_info(file, info)
    }

    /// Creates a validated zero-copy tensor reference from a [`TensorInfo`] inside `file`.
    pub fn from_tensor_info(file: &'a GgufFile, info: &TensorInfo) -> Result<Self> {
        let (ne0_u64, ne1_u64) = match info.dims.as_slice() {
            [d0] => (*d0, 1u64),
            [d0, d1] => (*d0, *d1),
            dims => {
                return Err(GgufError::InvalidTensorDimensions {
                    name: info.name.clone(),
                    reason: format!("expected 1D or 2D tensor, got {}D ({dims:?})", dims.len()),
                });
            }
        };
        let ne0 = usize::try_from(ne0_u64).map_err(|_| {
            GgufError::BoundsOverflow(format!(
                "tensor '{}' ne0={ne0_u64} exceeds usize::MAX",
                info.name
            ))
        })?;
        let ne1 = usize::try_from(ne1_u64).map_err(|_| {
            GgufError::BoundsOverflow(format!(
                "tensor '{}' ne1={ne1_u64} exceeds usize::MAX",
                info.name
            ))
        })?;
        let data = file.tensor_data(info)?;
        Self::new_named(&info.name, data, info.ggml_type, ne0, ne1)
    }

    fn new_named(
        name: &str,
        data: &'a [u8],
        ggml_type: GgmlType,
        ne0: usize,
        ne1: usize,
    ) -> Result<Self> {
        let format = SupportedQuant::try_from_ggml(ggml_type)?;
        if ne0 == 0 || ne1 == 0 {
            return Err(GgufError::InvalidTensorDimensions {
                name: name.to_string(),
                reason: format!("dimensions must be non-zero, got [{ne0}, {ne1}]"),
            });
        }

        let (block_elems, block_bytes) = ggml_type.block_info();
        if !ne0.is_multiple_of(block_elems) {
            return Err(GgufError::TensorBlockAlignment {
                name: name.to_string(),
                elements: ne0 as u64,
                block_elems,
                ggml_type: ggml_type.to_string(),
            });
        }
        let n_blocks_per_row = ne0 / block_elems;
        let row_bytes = n_blocks_per_row.checked_mul(block_bytes).ok_or_else(|| {
            GgufError::BoundsOverflow(format!(
                "tensor '{name}' row byte size overflows usize ({n_blocks_per_row} x {block_bytes})"
            ))
        })?;
        let expected_bytes = row_bytes.checked_mul(ne1).ok_or_else(|| {
            GgufError::BoundsOverflow(format!(
                "tensor '{name}' total byte size overflows usize ({row_bytes} x {ne1})"
            ))
        })?;
        if data.len() != expected_bytes {
            return Err(GgufError::ShapeMismatch {
                name: name.to_string(),
                expected: format!("{expected_bytes} bytes for [{ne0}, {ne1}] {ggml_type}"),
                actual: format!("{} bytes", data.len()),
            });
        }

        Ok(Self {
            data,
            format,
            ne0,
            ne1,
            row_bytes,
        })
    }

    /// Underlying zero-copy payload bytes.
    pub const fn data(&self) -> &'a [u8] {
        self.data
    }

    /// GGML quantization type of this tensor.
    pub const fn ggml_type(&self) -> GgmlType {
        self.format.ggml_type()
    }

    /// Inner-most dimension (elements per row / input features).
    pub const fn ne0(&self) -> usize {
        self.ne0
    }

    /// Outer dimension (number of rows / output features; `1` for 1D tensors).
    pub const fn ne1(&self) -> usize {
        self.ne1
    }

    /// Encoded byte stride of a single row of `ne0` elements.
    pub const fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// Returns the raw encoded byte slice for row `row`.
    pub fn row_data(&self, row: usize) -> Result<&'a [u8]> {
        if row >= self.ne1 {
            return Err(GgufError::InvalidArgument(format!(
                "row index {row} out of bounds for ne1={}",
                self.ne1
            )));
        }
        Ok(self.row_slice(row))
    }

    /// Dequantizes row `row` directly into `dst` (length must equal `self.ne0()`).
    pub fn dequantize_row(&self, row: usize, dst: &mut [f32]) -> Result<()> {
        if dst.len() != self.ne0 {
            return Err(GgufError::InvalidArgument(format!(
                "destination row length {} does not match ne0={}",
                dst.len(),
                self.ne0
            )));
        }
        let src = self.row_data(row)?;
        match self.format {
            SupportedQuant::F32 => dequantize_row_f32(src, dst),
            SupportedQuant::F16 => dequantize_row_f16(src, dst),
            SupportedQuant::Q8_0 => dequantize_row_q8_0(src, dst),
            SupportedQuant::Q4_0 => dequantize_row_q4_0(src, dst),
            SupportedQuant::Q4_K => dequantize_row_q4_k(src, dst),
        }
        Ok(())
    }

    /// Computes the fused quantized dot product between row `row` and `x`.
    pub fn vec_dot_row(&self, row: usize, x: &[f32]) -> Result<f32> {
        if x.len() != self.ne0 {
            return Err(GgufError::InvalidArgument(format!(
                "input vector length {} does not match ne0={}",
                x.len(),
                self.ne0
            )));
        }
        let src = self.row_data(row)?;
        Ok(self.vec_dot_slice(src, x))
    }

    /// Fast internal row dot product used by [`crate::ops::matvec`] after caller-level shape checks.
    #[inline]
    pub(crate) fn vec_dot_row_checked(&self, row: usize, x: &[f32]) -> f32 {
        debug_assert!(row < self.ne1);
        debug_assert_eq!(x.len(), self.ne0);
        self.vec_dot_slice(self.row_slice(row), x)
    }

    #[inline]
    fn row_slice(&self, row: usize) -> &'a [u8] {
        let start = row * self.row_bytes;
        &self.data[start..start + self.row_bytes]
    }

    #[inline]
    fn vec_dot_slice(&self, weights_row: &[u8], x: &[f32]) -> f32 {
        match self.format {
            SupportedQuant::F32 => vec_dot_f32(weights_row, x),
            SupportedQuant::F16 => vec_dot_f16(weights_row, x),
            SupportedQuant::Q8_0 => vec_dot_q8_0(weights_row, x),
            SupportedQuant::Q4_0 => vec_dot_q4_0(weights_row, x),
            SupportedQuant::Q4_K => vec_dot_q4_k(weights_row, x),
        }
    }
}

/// Validates and dispatches row dequantization for any supported [`GgmlType`].
pub fn dequantize_row(ggml_type: GgmlType, src: &[u8], dst: &mut [f32]) -> Result<()> {
    let format = SupportedQuant::try_from_ggml(ggml_type)?;
    let expected = row_byte_size(ggml_type, dst.len())?;
    if src.len() != expected {
        return Err(GgufError::InvalidArgument(format!(
            "dequantize_row({ggml_type}): expected {expected} source bytes for {} elements, got {}",
            dst.len(),
            src.len()
        )));
    }
    match format {
        SupportedQuant::F32 => dequantize_row_f32(src, dst),
        SupportedQuant::F16 => dequantize_row_f16(src, dst),
        SupportedQuant::Q8_0 => dequantize_row_q8_0(src, dst),
        SupportedQuant::Q4_0 => dequantize_row_q4_0(src, dst),
        SupportedQuant::Q4_K => dequantize_row_q4_k(src, dst),
    }
    Ok(())
}

/// Validates and dispatches a fused row dot product for any supported [`GgmlType`].
pub fn vec_dot(ggml_type: GgmlType, weights_row: &[u8], x: &[f32]) -> Result<f32> {
    let format = SupportedQuant::try_from_ggml(ggml_type)?;
    let expected = row_byte_size(ggml_type, x.len())?;
    if weights_row.len() != expected {
        return Err(GgufError::InvalidArgument(format!(
            "vec_dot({ggml_type}): expected {expected} weight bytes for {} elements, got {}",
            x.len(),
            weights_row.len()
        )));
    }
    Ok(match format {
        SupportedQuant::F32 => vec_dot_f32(weights_row, x),
        SupportedQuant::F16 => vec_dot_f16(weights_row, x),
        SupportedQuant::Q8_0 => vec_dot_q8_0(weights_row, x),
        SupportedQuant::Q4_0 => vec_dot_q4_0(weights_row, x),
        SupportedQuant::Q4_K => vec_dot_q4_k(weights_row, x),
    })
}

/// Dequantizes a row of little-endian IEEE 754 `F32` values into `dst`.
pub fn dequantize_row_f32(src: &[u8], dst: &mut [f32]) {
    assert_eq!(
        src.len(),
        dst.len() * 4,
        "F32 src byte length ({}) must equal dst.len() * 4 ({})",
        src.len(),
        dst.len() * 4
    );
    let (chunks, rem) = src.as_chunks::<4>();
    debug_assert!(rem.is_empty());
    for (bytes, out) in chunks.iter().zip(dst.iter_mut()) {
        *out = f32::from_le_bytes(*bytes);
    }
}

/// Computes the dot product between a little-endian `F32` weight row and `x`.
pub fn vec_dot_f32(weights_row: &[u8], x: &[f32]) -> f32 {
    assert_eq!(
        weights_row.len(),
        x.len() * 4,
        "F32 weights_row byte length ({}) must equal x.len() * 4 ({})",
        weights_row.len(),
        x.len() * 4
    );
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        neon::vec_dot_f32_neon(weights_row, x)
    }
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    {
        vec_dot_f32_scalar(weights_row, x)
    }
}

/// Scalar reference `F32` dot product (used on non-little-endian-`aarch64` targets and parity tests).
#[cfg(any(not(all(target_arch = "aarch64", target_endian = "little")), test))]
pub(crate) fn vec_dot_f32_scalar(weights_row: &[u8], x: &[f32]) -> f32 {
    let (w_elems, rem) = weights_row.as_chunks::<4>();
    debug_assert!(rem.is_empty());
    let mut sum = 0.0_f64;
    for (bytes, &xv) in w_elems.iter().zip(x.iter()) {
        sum += f64::from(f32::from_le_bytes(*bytes)) * f64::from(xv);
    }
    sum as f32
}

/// Dequantizes a row of little-endian IEEE 754 `F16` values into `dst`.
pub fn dequantize_row_f16(src: &[u8], dst: &mut [f32]) {
    assert_eq!(
        src.len(),
        dst.len() * 2,
        "F16 src byte length ({}) must equal dst.len() * 2 ({})",
        src.len(),
        dst.len() * 2
    );
    let (chunks, rem) = src.as_chunks::<2>();
    debug_assert!(rem.is_empty());
    for (bytes, out) in chunks.iter().zip(dst.iter_mut()) {
        *out = f16::from_le_bytes(*bytes).to_f32();
    }
}

/// Computes the fused dot product between a little-endian `F16` weight row and `x`.
pub fn vec_dot_f16(weights_row: &[u8], x: &[f32]) -> f32 {
    assert_eq!(
        weights_row.len(),
        x.len() * 2,
        "F16 weights_row byte length ({}) must equal x.len() * 2 ({})",
        weights_row.len(),
        x.len() * 2
    );
    let (w_elems, rem) = weights_row.as_chunks::<2>();
    debug_assert!(rem.is_empty());
    let mut sum = 0.0_f64;
    for (bytes, &xv) in w_elems.iter().zip(x.iter()) {
        sum += f64::from(f16::from_le_bytes(*bytes).to_f32()) * f64::from(xv);
    }
    sum as f32
}

/// Dequantizes a row of GGML `Q8_0` blocks (`32` elements / `34` bytes) into `dst`.
///
/// Block layout: `[d: f16 (2 B)][qs: [i8; 32]]`, formula `out[i] = d * qs[i] as f32`.
pub fn dequantize_row_q8_0(src: &[u8], dst: &mut [f32]) {
    assert!(
        dst.len().is_multiple_of(QK8_0),
        "Q8_0 dst length ({}) must be a multiple of {QK8_0}",
        dst.len()
    );
    let expected = (dst.len() / QK8_0) * Q8_0_BLOCK_BYTES;
    assert_eq!(
        src.len(),
        expected,
        "Q8_0 src byte length ({}) must equal {expected}",
        src.len()
    );

    let (src_blocks, src_rem) = src.as_chunks::<Q8_0_BLOCK_BYTES>();
    let (dst_blocks, dst_rem) = dst.as_chunks_mut::<QK8_0>();
    debug_assert!(src_rem.is_empty() && dst_rem.is_empty());

    for (block, out_block) in src_blocks.iter().zip(dst_blocks.iter_mut()) {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let qs = &block[2..];
        for (i, out) in out_block.iter_mut().enumerate() {
            *out = d * f32::from(qs[i] as i8);
        }
    }
}

/// Computes the fused dot product between a GGML `Q8_0` weight row and `x`.
pub fn vec_dot_q8_0(weights_row: &[u8], x: &[f32]) -> f32 {
    assert!(
        x.len().is_multiple_of(QK8_0),
        "Q8_0 input length ({}) must be a multiple of {QK8_0}",
        x.len()
    );
    let expected = (x.len() / QK8_0) * Q8_0_BLOCK_BYTES;
    assert_eq!(
        weights_row.len(),
        expected,
        "Q8_0 weights_row byte length ({}) must equal {expected}",
        weights_row.len()
    );
    #[cfg(target_arch = "aarch64")]
    {
        neon::vec_dot_q8_0_neon(weights_row, x)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        vec_dot_q8_0_scalar(weights_row, x)
    }
}

/// Scalar reference `Q8_0` fused dot product (used on non-`aarch64` targets and parity tests).
#[cfg(any(not(target_arch = "aarch64"), test))]
pub(crate) fn vec_dot_q8_0_scalar(weights_row: &[u8], x: &[f32]) -> f32 {
    let (w_blocks, w_rem) = weights_row.as_chunks::<Q8_0_BLOCK_BYTES>();
    let (x_blocks, x_rem) = x.as_chunks::<QK8_0>();
    debug_assert!(w_rem.is_empty() && x_rem.is_empty());

    let mut sum = 0.0_f64;
    for (block, x_block) in w_blocks.iter().zip(x_blocks.iter()) {
        let d = f64::from(f16::from_le_bytes([block[0], block[1]]).to_f32());
        let qs = &block[2..];
        let mut block_sum = 0.0_f64;
        for i in 0..QK8_0 {
            block_sum += f64::from(qs[i] as i8) * f64::from(x_block[i]);
        }
        sum += d * block_sum;
    }
    sum as f32
}

/// Dequantizes a row of GGML `Q4_0` blocks (`32` elements / `18` bytes) into `dst`.
///
/// Block layout: `[d: f16 (2 B)][qs: [u8; 16]]` with GGML **split-nibble** ordering:
/// - `out[i]      = d * ((qs[i] & 0x0F) as i32 - 8) as f32` for `i in 0..16` (low nibbles)
/// - `out[i + 16] = d * ((qs[i] >> 4)   as i32 - 8) as f32` for `i in 0..16` (high nibbles)
pub fn dequantize_row_q4_0(src: &[u8], dst: &mut [f32]) {
    assert!(
        dst.len().is_multiple_of(QK4_0),
        "Q4_0 dst length ({}) must be a multiple of {QK4_0}",
        dst.len()
    );
    let expected = (dst.len() / QK4_0) * Q4_0_BLOCK_BYTES;
    assert_eq!(
        src.len(),
        expected,
        "Q4_0 src byte length ({}) must equal {expected}",
        src.len()
    );

    let (src_blocks, src_rem) = src.as_chunks::<Q4_0_BLOCK_BYTES>();
    let (dst_blocks, dst_rem) = dst.as_chunks_mut::<QK4_0>();
    debug_assert!(src_rem.is_empty() && dst_rem.is_empty());

    for (block, out_block) in src_blocks.iter().zip(dst_blocks.iter_mut()) {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let qs = &block[2..];
        for i in 0..16 {
            let byte = qs[i];
            let q0 = ((byte & 0x0F) as i32 - 8) as f32;
            let q1 = ((byte >> 4) as i32 - 8) as f32;
            out_block[i] = d * q0;
            out_block[i + 16] = d * q1;
        }
    }
}

/// Computes the fused dot product between a GGML `Q4_0` weight row and `x`
/// using GGML split-nibble indexing (`0..16` low nibbles, `16..32` high nibbles).
pub fn vec_dot_q4_0(weights_row: &[u8], x: &[f32]) -> f32 {
    assert!(
        x.len().is_multiple_of(QK4_0),
        "Q4_0 input length ({}) must be a multiple of {QK4_0}",
        x.len()
    );
    let expected = (x.len() / QK4_0) * Q4_0_BLOCK_BYTES;
    assert_eq!(
        weights_row.len(),
        expected,
        "Q4_0 weights_row byte length ({}) must equal {expected}",
        weights_row.len()
    );
    #[cfg(target_arch = "aarch64")]
    {
        neon::vec_dot_q4_0_neon(weights_row, x)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        vec_dot_q4_0_scalar(weights_row, x)
    }
}

/// Scalar reference `Q4_0` fused dot product (used on non-`aarch64` targets and parity tests).
#[cfg(any(not(target_arch = "aarch64"), test))]
pub(crate) fn vec_dot_q4_0_scalar(weights_row: &[u8], x: &[f32]) -> f32 {
    let (w_blocks, w_rem) = weights_row.as_chunks::<Q4_0_BLOCK_BYTES>();
    let (x_blocks, x_rem) = x.as_chunks::<QK4_0>();
    debug_assert!(w_rem.is_empty() && x_rem.is_empty());

    let mut sum = 0.0_f64;
    for (block, x_block) in w_blocks.iter().zip(x_blocks.iter()) {
        let d = f64::from(f16::from_le_bytes([block[0], block[1]]).to_f32());
        let qs = &block[2..];
        let mut block_sum = 0.0_f64;
        for i in 0..16 {
            let byte = qs[i];
            let q0 = f64::from((byte & 0x0F) as i32 - 8);
            let q1 = f64::from((byte >> 4) as i32 - 8);
            block_sum += q0 * f64::from(x_block[i]) + q1 * f64::from(x_block[i + 16]);
        }
        sum += d * block_sum;
    }
    sum as f32
}

/// Unpacks the 6-bit sub-block scale `sc` and 6-bit minimum `m` for sub-block `j` (`0..8`)
/// from a GGML `Q4_K` 12-byte `scales` array, matching llama.cpp `get_scale_min_k4`.
///
/// - For `j < 4`: `sc = scales[j] & 63`, `m = scales[j + 4] & 63`.
/// - For `j >= 4`:
///   `sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4)`,
///   `m  = (scales[j + 4] >> 4)   | ((scales[j] >> 6) << 4)`.
#[inline]
pub fn get_scale_min_k4(j: usize, scales: &[u8; K_SCALE_SIZE]) -> (u8, u8) {
    assert!(
        j < 8,
        "Q4_K sub-block index {j} out of bounds (expected 0..8)"
    );
    if j < 4 {
        let sc = scales[j] & 63;
        let m = scales[j + 4] & 63;
        (sc, m)
    } else {
        let sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (sc, m)
    }
}

/// Packs eight 6-bit sub-block scales (`sc[0..8]`, each `0..=63`) and eight 6-bit
/// minimums (`m[0..8]`, each `0..=63`) into the 12-byte GGML `Q4_K` `scales` array.
pub fn pack_scale_min_k4(sc: &[u8; 8], m: &[u8; 8]) -> [u8; K_SCALE_SIZE] {
    let mut scales = [0u8; K_SCALE_SIZE];
    for j in 0..4 {
        assert!(
            sc[j] < 64,
            "Q4_K scale sc[{j}]={} exceeds 6-bit max 63",
            sc[j]
        );
        assert!(m[j] < 64, "Q4_K min m[{j}]={} exceeds 6-bit max 63", m[j]);
        scales[j] = sc[j] & 63;
        scales[j + 4] = m[j] & 63;
    }
    for j in 4..8 {
        assert!(
            sc[j] < 64,
            "Q4_K scale sc[{j}]={} exceeds 6-bit max 63",
            sc[j]
        );
        assert!(m[j] < 64, "Q4_K min m[{j}]={} exceeds 6-bit max 63", m[j]);
        scales[j + 4] = (sc[j] & 0x0F) | ((m[j] & 0x0F) << 4);
        scales[j - 4] |= (sc[j] >> 4) << 6;
        scales[j] |= (m[j] >> 4) << 6;
    }
    scales
}

/// Encodes one exact 144-byte GGML `Q4_K` super-block from explicit super-block scales,
/// eight 6-bit sub-block scale/min pairs, and 256 4-bit quantized weights (`0..=15`).
pub fn encode_q4_k_block(
    d: f16,
    dmin: f16,
    sc: &[u8; 8],
    m: &[u8; 8],
    quants: &[u8; QK_K],
) -> [u8; Q4_K_BLOCK_BYTES] {
    let mut block = [0u8; Q4_K_BLOCK_BYTES];
    block[0..2].copy_from_slice(&d.to_le_bytes());
    block[2..4].copy_from_slice(&dmin.to_le_bytes());
    block[4..16].copy_from_slice(&pack_scale_min_k4(sc, m));

    let qs = &mut block[16..144];
    for chunk in 0..4 {
        let base = chunk * 64;
        for l in 0..32 {
            let q0 = quants[base + l];
            let q1 = quants[base + 32 + l];
            assert!(q0 < 16, "Q4_K quant q0={q0} exceeds 4-bit max 15");
            assert!(q1 < 16, "Q4_K quant q1={q1} exceeds 4-bit max 15");
            qs[chunk * 32 + l] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
        }
    }
    block
}

/// Copies the 12-byte packed scale/min table from a `Q4_K` super-block without fallible slice casts.
#[inline]
fn extract_q4_k_scales(block: &[u8; Q4_K_BLOCK_BYTES]) -> [u8; K_SCALE_SIZE] {
    std::array::from_fn(|i| block[4 + i])
}

/// Dequantizes a row of GGML `Q4_K` super-blocks (`256` elements / `144` bytes) into `dst`,
/// matching llama.cpp `dequantize_row_q4_K`.
///
/// Each super-block comprises 4 chunks of 64 values (`32` bytes of `qs` per chunk):
/// - First 32 elements use low nibbles (`q[l] & 0x0F`) with sub-block `2 * chunk`.
/// - Next 32 elements use high nibbles (`q[l] >> 4`) with sub-block `2 * chunk + 1`.
/// - Dequantization formula: `d * sc * q - dmin * m`.
pub fn dequantize_row_q4_k(src: &[u8], dst: &mut [f32]) {
    assert!(
        dst.len().is_multiple_of(QK_K),
        "Q4_K dst length ({}) must be a multiple of {QK_K}",
        dst.len()
    );
    let expected = (dst.len() / QK_K) * Q4_K_BLOCK_BYTES;
    assert_eq!(
        src.len(),
        expected,
        "Q4_K src byte length ({}) must equal {expected}",
        src.len()
    );

    let (src_blocks, src_rem) = src.as_chunks::<Q4_K_BLOCK_BYTES>();
    let (dst_blocks, dst_rem) = dst.as_chunks_mut::<QK_K>();
    debug_assert!(src_rem.is_empty() && dst_rem.is_empty());

    for (block, out_block) in src_blocks.iter().zip(dst_blocks.iter_mut()) {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let dmin = f16::from_le_bytes([block[2], block[3]]).to_f32();
        let scales = extract_q4_k_scales(block);
        let qs = &block[16..144];

        for chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(2 * chunk, &scales);
            let (sc2, m2) = get_scale_min_k4(2 * chunk + 1, &scales);
            let d1 = d * f32::from(sc1);
            let min1 = dmin * f32::from(m1);
            let d2 = d * f32::from(sc2);
            let min2 = dmin * f32::from(m2);

            let q = &qs[chunk * 32..(chunk + 1) * 32];
            let out_lo = &mut out_block[chunk * 64..chunk * 64 + 32];
            for l in 0..32 {
                out_lo[l] = d1 * f32::from(q[l] & 0x0F) - min1;
            }
            let out_hi = &mut out_block[chunk * 64 + 32..chunk * 64 + 64];
            for l in 0..32 {
                out_hi[l] = d2 * f32::from(q[l] >> 4) - min2;
            }
        }
    }
}

/// Computes the fused dot product between a GGML `Q4_K` weight row and `x`.
pub fn vec_dot_q4_k(weights_row: &[u8], x: &[f32]) -> f32 {
    assert!(
        x.len().is_multiple_of(QK_K),
        "Q4_K input length ({}) must be a multiple of {QK_K}",
        x.len()
    );
    let expected = (x.len() / QK_K) * Q4_K_BLOCK_BYTES;
    assert_eq!(
        weights_row.len(),
        expected,
        "Q4_K weights_row byte length ({}) must equal {expected}",
        weights_row.len()
    );
    #[cfg(target_arch = "aarch64")]
    {
        neon::vec_dot_q4_k_neon(weights_row, x)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        vec_dot_q4_k_scalar(weights_row, x)
    }
}

/// Scalar reference `Q4_K` fused dot product (used on non-`aarch64` targets and parity tests).
#[cfg(any(not(target_arch = "aarch64"), test))]
pub(crate) fn vec_dot_q4_k_scalar(weights_row: &[u8], x: &[f32]) -> f32 {
    let (w_blocks, w_rem) = weights_row.as_chunks::<Q4_K_BLOCK_BYTES>();
    let (x_blocks, x_rem) = x.as_chunks::<QK_K>();
    debug_assert!(w_rem.is_empty() && x_rem.is_empty());

    let mut sum = 0.0_f64;
    for (block, x_block) in w_blocks.iter().zip(x_blocks.iter()) {
        let d = f64::from(f16::from_le_bytes([block[0], block[1]]).to_f32());
        let dmin = f64::from(f16::from_le_bytes([block[2], block[3]]).to_f32());
        let scales = extract_q4_k_scales(block);
        let qs = &block[16..144];

        for chunk in 0..4 {
            let (sc1, m1) = get_scale_min_k4(2 * chunk, &scales);
            let (sc2, m2) = get_scale_min_k4(2 * chunk + 1, &scales);
            let d1 = d * f64::from(sc1);
            let min1 = dmin * f64::from(m1);
            let d2 = d * f64::from(sc2);
            let min2 = dmin * f64::from(m2);

            let q = &qs[chunk * 32..(chunk + 1) * 32];
            let x_lo = &x_block[chunk * 64..chunk * 64 + 32];
            let x_hi = &x_block[chunk * 64 + 32..chunk * 64 + 64];

            for l in 0..32 {
                let byte = q[l];
                let w_lo = d1 * f64::from(byte & 0x0F) - min1;
                let w_hi = d2 * f64::from(byte >> 4) - min2;
                sum += w_lo * f64::from(x_lo[l]) + w_hi * f64::from(x_hi[l]);
            }
        }
    }
    sum as f32
}

/// Safe-wrapped AArch64 NEON dot-product fast paths using `float64x2_t` FMA (`vfmaq_f64`)
/// to preserve full `f64` cancellation resistance while accelerating `F32`, `Q8_0`, `Q4_0`,
/// and `Q4_K` matrix-vector multiplies.
#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::{
        float64x2_t, int8x16_t, uint8x16_t, vaddvq_f64, vandq_u8, vcvt_f64_f32, vcvt_high_f64_f32,
        vcvtq_f32_s32, vcvtq_f32_u32, vdupq_n_f64, vdupq_n_s8, vdupq_n_u8, vfmaq_f64,
        vget_high_s16, vget_high_s8, vget_high_u16, vget_high_u8, vget_low_f32, vget_low_s16,
        vget_low_s8, vget_low_u16, vget_low_u8, vld1q_f32, vld1q_s8, vld1q_u8, vmovl_s16, vmovl_s8,
        vmovl_u16, vmovl_u8, vmulq_f64, vreinterpretq_s8_u8, vshrq_n_u8, vsubq_f64, vsubq_s8,
    };

    use super::{
        extract_q4_k_scales, get_scale_min_k4, Q4_0_BLOCK_BYTES, Q4_K_BLOCK_BYTES,
        Q8_0_BLOCK_BYTES, QK4_0, QK8_0, QK_K,
    };
    use half::f16;

    /// Widens 16 signed `i8` quants to `f64` and accumulates `q * x` into `acc`.
    ///
    /// # Safety
    /// Caller must guarantee `x_ptr` is valid for reading 16 contiguous `f32` values.
    #[inline]
    unsafe fn fma_s8x16_with_f32(
        mut acc: float64x2_t,
        q: int8x16_t,
        x_ptr: *const f32,
    ) -> float64x2_t {
        let lo_s16 = vmovl_s8(vget_low_s8(q));
        let hi_s16 = vmovl_s8(vget_high_s8(q));

        let g0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_s16)));
        let x0 = vld1q_f32(x_ptr);
        acc = vfmaq_f64(
            acc,
            vcvt_f64_f32(vget_low_f32(g0)),
            vcvt_f64_f32(vget_low_f32(x0)),
        );
        acc = vfmaq_f64(acc, vcvt_high_f64_f32(g0), vcvt_high_f64_f32(x0));

        let g1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_s16)));
        let x1 = vld1q_f32(x_ptr.add(4));
        acc = vfmaq_f64(
            acc,
            vcvt_f64_f32(vget_low_f32(g1)),
            vcvt_f64_f32(vget_low_f32(x1)),
        );
        acc = vfmaq_f64(acc, vcvt_high_f64_f32(g1), vcvt_high_f64_f32(x1));

        let g2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_s16)));
        let x2 = vld1q_f32(x_ptr.add(8));
        acc = vfmaq_f64(
            acc,
            vcvt_f64_f32(vget_low_f32(g2)),
            vcvt_f64_f32(vget_low_f32(x2)),
        );
        acc = vfmaq_f64(acc, vcvt_high_f64_f32(g2), vcvt_high_f64_f32(x2));

        let g3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_s16)));
        let x3 = vld1q_f32(x_ptr.add(12));
        acc = vfmaq_f64(
            acc,
            vcvt_f64_f32(vget_low_f32(g3)),
            vcvt_f64_f32(vget_low_f32(x3)),
        );
        acc = vfmaq_f64(acc, vcvt_high_f64_f32(g3), vcvt_high_f64_f32(x3));

        acc
    }

    /// Widens 16 unsigned 4-bit quants (`0..=15`) to `f64`, computes `w = d * q - m`,
    /// and accumulates `w * x` into `acc` directly in `f64`.
    ///
    /// # Safety
    /// Caller must guarantee `x_ptr` is valid for reading 16 contiguous `f32` values.
    #[inline]
    unsafe fn fma_u8x16_affine_with_f32(
        mut acc: float64x2_t,
        q: uint8x16_t,
        d_vec: float64x2_t,
        m_vec: float64x2_t,
        x_ptr: *const f32,
    ) -> float64x2_t {
        let lo_u16 = vmovl_u8(vget_low_u8(q));
        let hi_u16 = vmovl_u8(vget_high_u8(q));

        let groups = [
            vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo_u16))),
            vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo_u16))),
            vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi_u16))),
            vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi_u16))),
        ];
        for (i, &gf) in groups.iter().enumerate() {
            let xv = vld1q_f32(x_ptr.add(i * 4));
            let w_lo = vsubq_f64(vmulq_f64(d_vec, vcvt_f64_f32(vget_low_f32(gf))), m_vec);
            let w_hi = vsubq_f64(vmulq_f64(d_vec, vcvt_high_f64_f32(gf)), m_vec);
            acc = vfmaq_f64(acc, w_lo, vcvt_f64_f32(vget_low_f32(xv)));
            acc = vfmaq_f64(acc, w_hi, vcvt_high_f64_f32(xv));
        }

        acc
    }

    #[cfg(target_endian = "little")]
    pub(super) fn vec_dot_f32_neon(weights_row: &[u8], x: &[f32]) -> f32 {
        use std::arch::aarch64::vreinterpretq_f32_u8;

        let n = x.len();
        debug_assert_eq!(weights_row.len(), n * 4);
        let simd_n = n & !3;

        // SAFETY: `i` advances by 4 while `i < simd_n <= n`, so `w_ptr + i*4` covers 16 bytes
        // (`weights_row.len() == n * 4`) via unaligned `vld1q_u8`, and `x_ptr + i` covers 4 `f32`s.
        let mut sum = unsafe {
            let mut acc = vdupq_n_f64(0.0);
            let w_ptr = weights_row.as_ptr();
            let x_ptr = x.as_ptr();
            let mut i = 0usize;
            while i < simd_n {
                let w_f32 = vreinterpretq_f32_u8(vld1q_u8(w_ptr.add(i * 4)));
                let x_f32 = vld1q_f32(x_ptr.add(i));
                acc = vfmaq_f64(
                    acc,
                    vcvt_f64_f32(vget_low_f32(w_f32)),
                    vcvt_f64_f32(vget_low_f32(x_f32)),
                );
                acc = vfmaq_f64(acc, vcvt_high_f64_f32(w_f32), vcvt_high_f64_f32(x_f32));
                i += 4;
            }
            vaddvq_f64(acc)
        };

        for (bytes, &xv) in weights_row[simd_n * 4..]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(x[simd_n..].iter())
        {
            sum += f64::from(f32::from_le_bytes(*bytes)) * f64::from(xv);
        }
        sum as f32
    }

    pub(super) fn vec_dot_q8_0_neon(weights_row: &[u8], x: &[f32]) -> f32 {
        let (w_blocks, w_rem) = weights_row.as_chunks::<Q8_0_BLOCK_BYTES>();
        let (x_blocks, x_rem) = x.as_chunks::<QK8_0>();
        debug_assert!(w_rem.is_empty() && x_rem.is_empty());

        let mut sum = 0.0_f64;
        for (block, x_block) in w_blocks.iter().zip(x_blocks.iter()) {
            let d = f64::from(f16::from_le_bytes([block[0], block[1]]).to_f32());
            let qs_ptr = block[2..].as_ptr().cast::<i8>();
            let x_ptr = x_block.as_ptr();
            // SAFETY: `block[2..]` has exactly 32 `i8` bytes and `x_block` has exactly 32 `f32`s.
            let block_dot = unsafe {
                let mut acc = vdupq_n_f64(0.0);
                let q0 = vld1q_s8(qs_ptr);
                let q1 = vld1q_s8(qs_ptr.add(16));
                acc = fma_s8x16_with_f32(acc, q0, x_ptr);
                acc = fma_s8x16_with_f32(acc, q1, x_ptr.add(16));
                vaddvq_f64(acc)
            };
            sum += d * block_dot;
        }
        sum as f32
    }

    pub(super) fn vec_dot_q4_0_neon(weights_row: &[u8], x: &[f32]) -> f32 {
        let (w_blocks, w_rem) = weights_row.as_chunks::<Q4_0_BLOCK_BYTES>();
        let (x_blocks, x_rem) = x.as_chunks::<QK4_0>();
        debug_assert!(w_rem.is_empty() && x_rem.is_empty());

        let mut sum = 0.0_f64;
        // SAFETY: `block[2..]` has exactly 16 packed bytes and `x_block` has exactly 32 `f32`s.
        unsafe {
            let mask_0f = vdupq_n_u8(0x0F);
            let bias_8 = vdupq_n_s8(8);
            for (block, x_block) in w_blocks.iter().zip(x_blocks.iter()) {
                let d = f64::from(f16::from_le_bytes([block[0], block[1]]).to_f32());
                let raw = vld1q_u8(block[2..].as_ptr());
                // Split-nibble layout: low nibbles -> indices 0..16, high nibbles -> indices 16..32.
                let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_0f)), bias_8);
                let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), bias_8);
                let x_ptr = x_block.as_ptr();
                let mut acc = vdupq_n_f64(0.0);
                acc = fma_s8x16_with_f32(acc, lo, x_ptr);
                acc = fma_s8x16_with_f32(acc, hi, x_ptr.add(16));
                sum += d * vaddvq_f64(acc);
            }
        }
        sum as f32
    }

    pub(super) fn vec_dot_q4_k_neon(weights_row: &[u8], x: &[f32]) -> f32 {
        let (w_blocks, w_rem) = weights_row.as_chunks::<Q4_K_BLOCK_BYTES>();
        let (x_blocks, x_rem) = x.as_chunks::<QK_K>();
        debug_assert!(w_rem.is_empty() && x_rem.is_empty());

        let mut sum = 0.0_f64;
        // SAFETY: Each `block` is 144 bytes (`qs` is 128 bytes = 4 chunks x 32 bytes) and
        // each `x_block` is 256 `f32`s (`4 chunks x (32 lo + 32 hi)`).
        unsafe {
            let mask_0f = vdupq_n_u8(0x0F);
            for (block, x_block) in w_blocks.iter().zip(x_blocks.iter()) {
                let d = f64::from(f16::from_le_bytes([block[0], block[1]]).to_f32());
                let dmin = f64::from(f16::from_le_bytes([block[2], block[3]]).to_f32());
                let scales = extract_q4_k_scales(block);
                let qs = &block[16..144];
                let mut acc = vdupq_n_f64(0.0);

                for chunk in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(2 * chunk, &scales);
                    let (sc2, m2) = get_scale_min_k4(2 * chunk + 1, &scales);
                    let d1_v = vdupq_n_f64(d * f64::from(sc1));
                    let m1_v = vdupq_n_f64(dmin * f64::from(m1));
                    let d2_v = vdupq_n_f64(d * f64::from(sc2));
                    let m2_v = vdupq_n_f64(dmin * f64::from(m2));

                    let q_ptr = qs.as_ptr().add(chunk * 32);
                    let x_lo_ptr = x_block.as_ptr().add(chunk * 64);
                    let x_hi_ptr = x_lo_ptr.add(32);

                    for half in 0..2 {
                        let raw = vld1q_u8(q_ptr.add(half * 16));
                        let lo = vandq_u8(raw, mask_0f);
                        let hi = vshrq_n_u8::<4>(raw);
                        acc =
                            fma_u8x16_affine_with_f32(acc, lo, d1_v, m1_v, x_lo_ptr.add(half * 16));
                        acc =
                            fma_u8x16_affine_with_f32(acc, hi, d2_v, m2_v, x_hi_ptr.add(half * 16));
                    }
                }
                sum += vaddvq_f64(acc);
            }
        }
        sum as f32
    }
}

/// Encodes `src` as little-endian `F32` bytes.
pub fn quantize_row_f32(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 4);
    for &v in src {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Encodes `src` as little-endian `F16` bytes.
pub fn quantize_row_f16(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 2);
    for &v in src {
        out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
    }
    out
}

/// Largest finite IEEE 754 binary16 magnitude (`65504.0`).
const F16_MAX_F64: f64 = 65_504.0;
/// Smallest positive subnormal IEEE 754 binary16 value (`2^-24`).
const F16_MIN_SUBNORMAL_F64: f64 = 5.960_464_477_539_063e-8;

fn ensure_all_finite(src: &[f32], ggml_type: GgmlType) -> Result<()> {
    if let Some((idx, &val)) = src.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(GgufError::InvalidArgument(format!(
            "quantize_row({ggml_type}): non-finite input {val} at index {idx}"
        )));
    }
    Ok(())
}

fn scale_to_f16_k4(max_val: f64, span_factor: f64) -> f16 {
    if max_val <= 0.0 {
        return f16::ZERO;
    }
    let scaled = (max_val / 63.0).min(F16_MAX_F64) as f32;
    let d = f16::from_f32(scaled);
    if d.to_f32() == 0.0 && max_val * span_factor >= 0.5 * F16_MIN_SUBNORMAL_F64 {
        f16::from_bits(1)
    } else {
        d
    }
}

/// Quantizes `src` into GGML `Q8_0` blocks (`32` elements / `34` bytes per block).
///
/// Rejects non-finite inputs, saturates block scales to finite `f16::MAX` rather
/// than overflowing `d` to infinity, and falls back to `f16` min positive subnormal
/// when small non-zero blocks would otherwise underflow `amax / 127.0` to zero.
pub fn quantize_row_q8_0(src: &[f32]) -> Result<Vec<u8>> {
    if !src.len().is_multiple_of(QK8_0) {
        return Err(GgufError::TensorBlockAlignment {
            name: "<row>".to_string(),
            elements: src.len() as u64,
            block_elems: QK8_0,
            ggml_type: GgmlType::Q8_0.to_string(),
        });
    }
    ensure_all_finite(src, GgmlType::Q8_0)?;
    let (blocks, rem) = src.as_chunks::<QK8_0>();
    debug_assert!(rem.is_empty());
    let mut out = Vec::with_capacity(blocks.len() * Q8_0_BLOCK_BYTES);
    for block in blocks {
        let amax = block
            .iter()
            .fold(0.0_f64, |m, &v| m.max(f64::from(v).abs()));
        let mut d_f16 = f16::from_f32((amax / 127.0).min(F16_MAX_F64) as f32);
        if d_f16.to_f32() == 0.0 && amax >= 0.5 * F16_MIN_SUBNORMAL_F64 {
            d_f16 = f16::from_bits(1);
        }
        let d = f64::from(d_f16.to_f32());
        let inv_d = if d == 0.0 { 0.0 } else { 1.0 / d };
        out.extend_from_slice(&d_f16.to_le_bytes());
        for &v in block {
            let q = (f64::from(v) * inv_d).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    Ok(out)
}

/// Quantizes `src` into GGML `Q4_0` blocks (`32` elements / `18` bytes per block)
/// using GGML split-nibble layout (`0..16` low nibbles, `16..32` high nibbles).
///
/// Rejects non-finite inputs, saturates block scales to finite `[-f16::MAX, f16::MAX]`
/// rather than overflowing `d` to infinity, and falls back to signed `f16` min subnormal
/// when small non-zero blocks would otherwise underflow `max_signed / -8.0` to zero.
pub fn quantize_row_q4_0(src: &[f32]) -> Result<Vec<u8>> {
    if !src.len().is_multiple_of(QK4_0) {
        return Err(GgufError::TensorBlockAlignment {
            name: "<row>".to_string(),
            elements: src.len() as u64,
            block_elems: QK4_0,
            ggml_type: GgmlType::Q4_0.to_string(),
        });
    }
    ensure_all_finite(src, GgmlType::Q4_0)?;
    let (blocks, rem) = src.as_chunks::<QK4_0>();
    debug_assert!(rem.is_empty());
    let mut out = Vec::with_capacity(blocks.len() * Q4_0_BLOCK_BYTES);
    for block in blocks {
        let mut amax = 0.0_f64;
        let mut max_signed = 0.0_f64;
        for &v in block {
            let vf = f64::from(v);
            let av = vf.abs();
            if av > amax {
                amax = av;
                max_signed = vf;
            }
        }
        let mut d_f16 = f16::from_f32((max_signed / -8.0).clamp(-F16_MAX_F64, F16_MAX_F64) as f32);
        if d_f16.to_f32() == 0.0 && amax >= 0.5 * F16_MIN_SUBNORMAL_F64 {
            d_f16 = if max_signed > 0.0 {
                f16::from_bits(0x8001)
            } else {
                f16::from_bits(0x0001)
            };
        }
        let d = f64::from(d_f16.to_f32());
        let inv_d = if d == 0.0 { 0.0 } else { 1.0 / d };
        out.extend_from_slice(&d_f16.to_le_bytes());
        for i in 0..16 {
            let q0 = (f64::from(block[i]) * inv_d + 8.5).floor().clamp(0.0, 15.0) as u8;
            let q1 = (f64::from(block[i + 16]) * inv_d + 8.5)
                .floor()
                .clamp(0.0, 15.0) as u8;
            out.push((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
    Ok(out)
}

/// Quantizes `src` into GGML `Q4_K` super-blocks (`256` elements / `144` bytes per super-block).
///
/// Rejects non-finite inputs, computes sub-block spans in `f64`, saturates super-block
/// scales to finite `f16::MAX`, and falls back to `f16` min positive subnormal / `sc_q = 1`
/// when small non-zero sub-blocks would otherwise underflow to zero.
pub fn quantize_row_q4_k(src: &[f32]) -> Result<Vec<u8>> {
    if !src.len().is_multiple_of(QK_K) {
        return Err(GgufError::TensorBlockAlignment {
            name: "<row>".to_string(),
            elements: src.len() as u64,
            block_elems: QK_K,
            ggml_type: GgmlType::Q4_K.to_string(),
        });
    }
    ensure_all_finite(src, GgmlType::Q4_K)?;
    let (super_blocks, rem) = src.as_chunks::<QK_K>();
    debug_assert!(rem.is_empty());
    let mut out = Vec::with_capacity(super_blocks.len() * Q4_K_BLOCK_BYTES);

    for super_block in super_blocks {
        let mut sub_scales = [0.0_f64; 8];
        let mut sub_mins = [0.0_f64; 8];
        let mut max_scale = 0.0_f64;
        let mut max_min = 0.0_f64;

        let (sub_blocks, sub_rem) = super_block.as_chunks::<32>();
        debug_assert!(sub_rem.is_empty());
        for (j, sub) in sub_blocks.iter().enumerate() {
            let mut min_v = 0.0_f64;
            let mut max_v = f64::from(sub[0]);
            for &v in sub {
                let vf = f64::from(v);
                if vf < min_v {
                    min_v = vf;
                }
                if vf > max_v {
                    max_v = vf;
                }
            }
            let m = -min_v;
            let sc = ((max_v - min_v) / 15.0).max(0.0);
            sub_scales[j] = sc;
            sub_mins[j] = m;
            if sc > max_scale {
                max_scale = sc;
            }
            if m > max_min {
                max_min = m;
            }
        }

        let d_f16 = scale_to_f16_k4(max_scale, 15.0);
        let dmin_f16 = scale_to_f16_k4(max_min, 1.0);
        let d = f64::from(d_f16.to_f32());
        let dmin = f64::from(dmin_f16.to_f32());

        let mut sc_q = [0u8; 8];
        let mut mn_q = [0u8; 8];
        for j in 0..8 {
            sc_q[j] = if d == 0.0 {
                0
            } else {
                let rounded = (sub_scales[j] / d).round().clamp(0.0, 63.0) as u8;
                if rounded == 0 && sub_scales[j] * 15.0 >= 0.5 * d {
                    1
                } else {
                    rounded
                }
            };
            mn_q[j] = if dmin == 0.0 {
                0
            } else {
                (sub_mins[j] / dmin).round().clamp(0.0, 63.0) as u8
            };
        }

        let mut quants = [0u8; QK_K];
        for j in 0..8 {
            let s = d * f64::from(sc_q[j]);
            let m = dmin * f64::from(mn_q[j]);
            for l in 0..32 {
                let v = f64::from(super_block[j * 32 + l]);
                quants[j * 32 + l] = if s == 0.0 {
                    0
                } else {
                    ((v + m) / s).round().clamp(0.0, 15.0) as u8
                };
            }
        }

        let block = encode_q4_k_block(d_f16, dmin_f16, &sc_q, &mn_q, &quants);
        out.extend_from_slice(&block);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgufValueType, GGUF_MAGIC};

    #[test]
    fn f32_and_f16_dequant_and_dot_match_exact_values() {
        let weights = [1.5_f32, -2.25, 0.0, 3.75, -0.5];
        let x = [2.0_f32, -1.0, 10.0, 0.5, -4.0];

        let f32_bytes = quantize_row_f32(&weights);
        let mut deq_f32 = vec![0.0_f32; weights.len()];
        dequantize_row(GgmlType::F32, &f32_bytes, &mut deq_f32).unwrap();
        assert_eq!(deq_f32, weights);
        let dot_f32 = vec_dot(GgmlType::F32, &f32_bytes, &x).unwrap();
        let expected_dot: f32 = weights.iter().zip(x.iter()).map(|(w, v)| w * v).sum();
        assert!((dot_f32 - expected_dot).abs() < 1e-6);

        let f16_bytes = quantize_row_f16(&weights);
        let mut deq_f16 = vec![0.0_f32; weights.len()];
        dequantize_row(GgmlType::F16, &f16_bytes, &mut deq_f16).unwrap();
        assert_eq!(deq_f16, weights);
        let dot_f16 = vec_dot(GgmlType::F16, &f16_bytes, &x).unwrap();
        assert!((dot_f16 - expected_dot).abs() < 1e-6);
    }

    #[test]
    fn q8_0_round_trip_and_fused_dot_match_dequant() {
        let mut src = Vec::with_capacity(64);
        let mut x = Vec::with_capacity(64);
        for i in 0..64 {
            src.push((i as f32 - 31.5) * 0.05);
            x.push(((i * 7) % 19) as f32 * 0.1 - 0.9);
        }
        let encoded = quantize_row_q8_0(&src).unwrap();
        assert_eq!(encoded.len(), 2 * Q8_0_BLOCK_BYTES);

        let mut deq = vec![0.0_f32; 64];
        dequantize_row(GgmlType::Q8_0, &encoded, &mut deq).unwrap();
        for (&orig, &rec) in src.iter().zip(deq.iter()) {
            assert!((orig - rec).abs() < 0.02, "orig={orig} rec={rec}");
        }

        let fused = vec_dot(GgmlType::Q8_0, &encoded, &x).unwrap();
        let ref_dot: f64 = deq
            .iter()
            .zip(x.iter())
            .map(|(&w, &v)| f64::from(w) * f64::from(v))
            .sum();
        assert!((f64::from(fused) - ref_dot).abs() < 1e-5);
    }

    #[test]
    fn q4_0_split_nibble_layout_maps_low_to_first_half_and_high_to_second_half() {
        let mut block = [0u8; Q4_0_BLOCK_BYTES];
        block[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        for i in 0..16 {
            let lo = (i as u8) & 0x0F; // 0..15 -> signed -8..7
            let hi = (15 - i as u8) & 0x0F; // 15..0 -> signed 7..-8
            block[2 + i] = lo | (hi << 4);
        }

        let mut out = [0.0_f32; 32];
        dequantize_row_q4_0(&block, &mut out);
        for i in 0..16 {
            let expected_lo = 0.5 * ((i as i32) - 8) as f32;
            let expected_hi = 0.5 * ((15 - i as i32) - 8) as f32;
            assert_eq!(out[i], expected_lo, "mismatch at low-nibble index {i}");
            assert_eq!(
                out[i + 16],
                expected_hi,
                "mismatch at high-nibble index {}",
                i + 16
            );
        }

        // One-hot input at index 16 must hit qs[0] high nibble (+7 * 0.5 = +3.5), not qs[8] low.
        let mut one_hot = [0.0_f32; 32];
        one_hot[16] = 1.0;
        assert_eq!(vec_dot_q4_0(&block, &one_hot), 3.5);
    }

    #[test]
    fn quantize_handles_all_zero_blocks_without_nan() {
        let zeros = [0.0_f32; 32];
        let q8 = quantize_row_q8_0(&zeros).unwrap();
        let mut out8 = [1.0_f32; 32];
        dequantize_row_q8_0(&q8, &mut out8);
        assert!(out8.iter().all(|&v| v == 0.0));

        let q4 = quantize_row_q4_0(&zeros).unwrap();
        let mut out4 = [1.0_f32; 32];
        dequantize_row_q4_0(&q4, &mut out4);
        assert!(out4.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn quantize_preserves_subnormal_scale_blocks_across_q8_0_q4_0_and_q4_k() {
        let q8 = quantize_row_q8_0(&[1e-6_f32; QK8_0]).unwrap();
        let mut out8 = [0.0_f32; QK8_0];
        dequantize_row_q8_0(&q8, &mut out8);
        assert!(out8.iter().all(|&v| (v - 1e-6).abs() < 4e-8));

        let q4_pos = quantize_row_q4_0(&[2e-7_f32; QK4_0]).unwrap();
        let mut out4_pos = [0.0_f32; QK4_0];
        dequantize_row_q4_0(&q4_pos, &mut out4_pos);
        assert!(out4_pos.iter().all(|&v| v > 0.0 && (v - 2e-7).abs() < 4e-8));

        let q4_neg = quantize_row_q4_0(&[-2e-7_f32; QK4_0]).unwrap();
        let mut out4_neg = [0.0_f32; QK4_0];
        dequantize_row_q4_0(&q4_neg, &mut out4_neg);
        assert!(out4_neg.iter().all(|&v| v < 0.0 && (v + 2e-7).abs() < 4e-8));

        let q4k = quantize_row_q4_k(&[4e-7_f32; QK_K]).unwrap();
        let mut out4k = [0.0_f32; QK_K];
        dequantize_row_q4_k(&q4k, &mut out4k);
        assert!(out4k.iter().all(|&v| v > 0.0 && (v - 4e-7).abs() < 4e-8));
    }

    #[test]
    fn quant_tensor_ref_validates_bounds_alignment_types_and_zero_copy_gguf() {
        // Unsupported type rejected.
        assert!(matches!(
            QuantTensorRef::new(&[0u8; 20], GgmlType::Q4_1, 32, 1),
            Err(GgufError::UnsupportedQuantType(_))
        ));

        // Zero dimensions rejected.
        assert!(matches!(
            QuantTensorRef::new(&[], GgmlType::F32, 0, 1),
            Err(GgufError::InvalidTensorDimensions { .. })
        ));

        // Row width not divisible by block size rejected (even if ne0 * ne1 is divisible!).
        assert!(matches!(
            QuantTensorRef::new(&[0u8; 18], GgmlType::Q4_0, 16, 2),
            Err(GgufError::TensorBlockAlignment { .. })
        ));

        // Wrong byte length rejected.
        assert!(matches!(
            QuantTensorRef::new(&[0u8; 12], GgmlType::F32, 4, 1),
            Err(GgufError::ShapeMismatch { .. })
        ));

        // Non-divisible row quantization rejected cleanly.
        assert!(matches!(
            quantize_row_q8_0(&[0.0; 30]),
            Err(GgufError::TensorBlockAlignment { .. })
        ));
        assert!(matches!(
            quantize_row_q4_0(&[0.0; 30]),
            Err(GgufError::TensorBlockAlignment { .. })
        ));

        // Zero-copy view from a real in-memory GgufFile.
        let mut raw = Vec::new();
        raw.extend_from_slice(&GGUF_MAGIC);
        raw.extend_from_slice(&3u32.to_le_bytes());
        raw.extend_from_slice(&1u64.to_le_bytes());
        raw.extend_from_slice(&1u64.to_le_bytes());

        let k = "general.name";
        raw.extend_from_slice(&(k.len() as u64).to_le_bytes());
        raw.extend_from_slice(k.as_bytes());
        raw.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
        raw.extend_from_slice(&4u64.to_le_bytes());
        raw.extend_from_slice(b"test");

        let t = "w";
        raw.extend_from_slice(&(t.len() as u64).to_le_bytes());
        raw.extend_from_slice(t.as_bytes());
        raw.extend_from_slice(&2u32.to_le_bytes());
        raw.extend_from_slice(&4u64.to_le_bytes()); // ne0 = 4
        raw.extend_from_slice(&2u64.to_le_bytes()); // ne1 = 2
        raw.extend_from_slice(&(GgmlType::F32 as u32).to_le_bytes());
        raw.extend_from_slice(&0u64.to_le_bytes());

        let aligned = (raw.len() + 31) & !31;
        raw.resize(aligned, 0);
        raw.extend_from_slice(&quantize_row_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]));

        let file = GgufFile::from_bytes(raw).unwrap();
        let view = QuantTensorRef::from_gguf(&file, "w").unwrap();
        assert_eq!(view.ne0(), 4);
        assert_eq!(view.ne1(), 2);
        assert_eq!(view.row_bytes(), 16);
        assert_eq!(view.ggml_type(), GgmlType::F32);

        let mut row1 = [0.0_f32; 4];
        view.dequantize_row(1, &mut row1).unwrap();
        assert_eq!(row1, [5.0, 6.0, 7.0, 8.0]);
        assert_eq!(view.vec_dot_row(1, &[1.0, 1.0, 1.0, 1.0]).unwrap(), 26.0);
        assert!(view.row_data(2).is_err());
        assert!(view.vec_dot_row(0, &[1.0, 2.0]).is_err());
    }

    #[test]
    fn q4_k_pack_and_unpack_scales_round_trip_all_8_sub_blocks() {
        // Values chosen to exercise all 6 bits (both lower 4 bits and upper 2 bits) in j=0..4 and j=4..8.
        let sc = [5, 19, 42, 63, 0, 17, 38, 61];
        let m = [1, 27, 50, 62, 15, 31, 48, 63];
        let packed = pack_scale_min_k4(&sc, &m);
        for j in 0..8 {
            let (got_sc, got_m) = get_scale_min_k4(j, &packed);
            assert_eq!(got_sc, sc[j], "scale mismatch at sub-block {j}");
            assert_eq!(got_m, m[j], "min mismatch at sub-block {j}");
        }
    }

    #[test]
    fn q4_k_dequant_and_fused_dot_match_exact_formula_and_quantize_round_trip() {
        let d = f16::from_f32(0.125);
        let dmin = f16::from_f32(0.0625);
        let sc = [3, 12, 29, 55, 7, 22, 47, 63];
        let m = [2, 9, 33, 41, 14, 25, 52, 60];
        let mut quants = [0u8; QK_K];
        for (idx, q) in quants.iter_mut().enumerate() {
            *q = ((idx * 5 + 3) % 16) as u8;
        }

        let block = encode_q4_k_block(d, dmin, &sc, &m, &quants);
        let mut out = [0.0_f32; QK_K];
        dequantize_row(GgmlType::Q4_K, &block, &mut out).unwrap();

        let d_f32 = d.to_f32();
        let dmin_f32 = dmin.to_f32();
        for j in 0..8 {
            let expected_d = d_f32 * f32::from(sc[j]);
            let expected_m = dmin_f32 * f32::from(m[j]);
            for l in 0..32 {
                let idx = j * 32 + l;
                let expected = expected_d * f32::from(quants[idx]) - expected_m;
                assert_eq!(out[idx], expected, "mismatch at Q4_K elem {idx}");
            }
        }

        let mut x = [0.0_f32; QK_K];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) - 127.5) * 0.01;
        }
        let fused = vec_dot(GgmlType::Q4_K, &block, &x).unwrap();
        let ref_dot: f64 = out
            .iter()
            .zip(x.iter())
            .map(|(&w, &v)| f64::from(w) * f64::from(v))
            .sum();
        assert!((f64::from(fused) - ref_dot).abs() < 1e-4);

        // Multi-superblock quantize -> dequantize -> QuantTensorRef round-trip.
        let src: Vec<f32> = (0..512)
            .map(|i| ((i as f32 * 0.13).sin()) * 1.5 - 0.25)
            .collect();
        let encoded = quantize_row_q4_k(&src).unwrap();
        assert_eq!(encoded.len(), 2 * Q4_K_BLOCK_BYTES);
        let tensor = QuantTensorRef::new(&encoded, GgmlType::Q4_K, 512, 1).unwrap();
        let mut rec = vec![0.0_f32; 512];
        tensor.dequantize_row(0, &mut rec).unwrap();
        let x512: Vec<f32> = (0..512).map(|i| ((i as f32) * 0.07).cos()).collect();
        let fused512 = tensor.vec_dot_row(0, &x512).unwrap();
        let ref512: f64 = rec
            .iter()
            .zip(x512.iter())
            .map(|(&w, &v)| f64::from(w) * f64::from(v))
            .sum();
        assert!((f64::from(fused512) - ref512).abs() < 1e-4);

        // Non-multiple of 256 rejected cleanly.
        assert!(matches!(
            quantize_row_q4_k(&[0.0; 128]),
            Err(GgufError::TensorBlockAlignment { .. })
        ));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn aarch64_neon_dot_kernels_match_scalar_across_lengths_and_edges() {
        let make_vec = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| (((i.wrapping_mul(53).wrapping_add(seed)) % 199) as f32 - 99.0) * 0.025)
                .collect()
        };
        let assert_rel_close = |got: f32, want: f32, label: &str| {
            let tol = 1e-6_f64 * f64::from(want).abs().max(1e-30);
            assert!(
                (f64::from(got) - f64::from(want)).abs() <= tol,
                "{label}: got={got:e} want={want:e} (tol={tol:e})"
            );
        };
        let with_misalign = |raw: &[u8], misalign: usize| -> Vec<u8> {
            let mut buf = vec![0x5Au8; misalign + raw.len() + 3];
            buf[misalign..misalign + raw.len()].copy_from_slice(raw);
            buf
        };

        // 1. F32 across tail and multi-block lengths (32..=1024) + misaligned slices
        #[cfg(target_endian = "little")]
        for len in [1usize, 3, 5, 32, 37, 64, 96, 128, 256, 512, 768, 1024] {
            let w = make_vec(len, 17);
            let x = make_vec(len, 73);
            let raw = quantize_row_f32(&w);
            let want = vec_dot_f32_scalar(&raw, &x);
            for misalign in 0..4usize {
                let padded = with_misalign(&raw, misalign);
                let got = neon::vec_dot_f32_neon(&padded[misalign..misalign + raw.len()], &x);
                assert_rel_close(
                    got,
                    want,
                    &format!("F32 NEON len={len} misalign={misalign}"),
                );
            }
        }

        // 2. Q8_0 and Q4_0 across all audit lengths (32, 64, 96, 128, 256, 512, 768, 1024) + misalign
        for len in [32usize, 64, 96, 128, 256, 512, 768, 1024] {
            let w = make_vec(len, 41 + len);
            let x = make_vec(len, 109 + len);

            let q8 = quantize_row_q8_0(&w).unwrap();
            let want8 = vec_dot_q8_0_scalar(&q8, &x);
            for misalign in 0..4usize {
                let padded = with_misalign(&q8, misalign);
                let got8 = neon::vec_dot_q8_0_neon(&padded[misalign..misalign + q8.len()], &x);
                assert_rel_close(
                    got8,
                    want8,
                    &format!("Q8_0 NEON len={len} misalign={misalign}"),
                );
            }

            let q4 = quantize_row_q4_0(&w).unwrap();
            let want4 = vec_dot_q4_0_scalar(&q4, &x);
            for misalign in 0..4usize {
                let padded = with_misalign(&q4, misalign);
                let got4 = neon::vec_dot_q4_0_neon(&padded[misalign..misalign + q4.len()], &x);
                assert_rel_close(
                    got4,
                    want4,
                    &format!("Q4_0 NEON len={len} misalign={misalign}"),
                );
            }
        }

        // 3. Q4_K across all super-block audit lengths (256, 512, 768, 1024) + misalign
        for len in [256usize, 512, 768, 1024] {
            let w = make_vec(len, 311 + len);
            let x = make_vec(len, 503 + len);
            let q4k = quantize_row_q4_k(&w).unwrap();
            let want = vec_dot_q4_k_scalar(&q4k, &x);
            for misalign in 0..4usize {
                let padded = with_misalign(&q4k, misalign);
                let got = neon::vec_dot_q4_k_neon(&padded[misalign..misalign + q4k.len()], &x);
                assert_rel_close(
                    got,
                    want,
                    &format!("Q4_K NEON len={len} misalign={misalign}"),
                );
            }
        }

        // 4. Edge cases: negative scale, subnormal f16 scale, i8::MIN, zero block, cancellation
        let mut q8_edge = [0u8; Q8_0_BLOCK_BYTES];
        q8_edge[0..2].copy_from_slice(&f16::from_f32(-0.25).to_le_bytes());
        for i in 0..32 {
            q8_edge[2 + i] = if i == 0 {
                i8::MIN as u8
            } else {
                (i as i8 - 16) as u8
            };
        }
        let x32 = make_vec(32, 9001);
        assert_rel_close(
            neon::vec_dot_q8_0_neon(&q8_edge, &x32),
            vec_dot_q8_0_scalar(&q8_edge, &x32),
            "Q8_0 NEON negative scale + i8::MIN",
        );

        let mut q4_sub = [0u8; Q4_0_BLOCK_BYTES];
        q4_sub[0..2].copy_from_slice(&f16::from_bits(1).to_le_bytes());
        for i in 0..16 {
            q4_sub[2 + i] = (i as u8) | (((15 - i) as u8) << 4);
        }
        let got_q4_sub = neon::vec_dot_q4_0_neon(&q4_sub, &x32);
        let want_q4_sub = vec_dot_q4_0_scalar(&q4_sub, &x32);
        assert!(got_q4_sub != 0.0 && want_q4_sub != 0.0);
        assert_rel_close(got_q4_sub, want_q4_sub, "Q4_0 NEON subnormal scale");

        // Intra-block cancellation in F32 & Q4_0 NEON
        let mut x_cancel = [0.1_f32; 32];
        x_cancel[0] = 1e6;
        x_cancel[31] = -1e6;
        #[cfg(target_endian = "little")]
        {
            let f32_ones = quantize_row_f32(&[1.0_f32; 32]);
            assert!((f64::from(neon::vec_dot_f32_neon(&f32_ones, &x_cancel)) - 3.0).abs() < 1e-4);
        }
        let q4_ones = quantize_row_q4_0(&[1.0_f32; 32]).unwrap();
        assert_rel_close(
            neon::vec_dot_q4_0_neon(&q4_ones, &x_cancel),
            vec_dot_q4_0_scalar(&q4_ones, &x_cancel),
            "Q4_0 NEON intra-block cancellation",
        );

        // Q4_K zero-weight cancellation + subnormal & negative scale NEON-vs-scalar parity
        let mut quants = [0u8; QK_K];
        quants.fill(4);
        let q4k_zero = encode_q4_k_block(
            f16::from_f32(0.5),
            f16::from_f32(1.0),
            &[20; 8],
            &[40; 8],
            &quants,
        );
        let x256_big = [1e6_f32; QK_K];
        assert!(neon::vec_dot_q4_k_neon(&q4k_zero, &x256_big).abs() < 1e-4);

        let x256 = make_vec(QK_K, 4242);
        for (i, q) in quants.iter_mut().enumerate() {
            *q = ((i * 5 + 1) % 16) as u8;
        }
        for (d_bits, dmin_bits) in [
            (0x0001u16, 0x8001u16),
            (0xB400, 0x3800),
            (0x7BFF, 0x0001),
            (0x0000, 0x8000),
        ] {
            let blk = encode_q4_k_block(
                f16::from_bits(d_bits),
                f16::from_bits(dmin_bits),
                &[5, 19, 37, 58, 11, 29, 46, 62],
                &[61, 43, 25, 13, 54, 38, 21, 7],
                &quants,
            );
            let got = neon::vec_dot_q4_k_neon(&blk, &x256);
            let want = vec_dot_q4_k_scalar(&blk, &x256);
            if d_bits == 0x0000 && dmin_bits == 0x8000 {
                assert_eq!(got, 0.0);
                assert_eq!(want, 0.0);
            } else {
                assert_rel_close(
                    got,
                    want,
                    &format!("Q4_K NEON edge d=0x{d_bits:04X} dmin=0x{dmin_bits:04X}"),
                );
            }
        }
    }
}
