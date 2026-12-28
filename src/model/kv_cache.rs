//! Pre-allocated per-layer key/value cache for autoregressive transformer decoding.

use std::mem::size_of;

use crate::error::{GgufError, Result};
use crate::model::config::ModelConfig;

/// Pre-allocated contiguous KV-cache storing keys and values for every layer and position.
///
/// Logical layout is `[n_layers][max_ctx_len][kv_dim]` where `kv_dim = n_kv_heads * head_dim`.
/// All memory is allocated once at construction time; [`Self::store`], [`Self::keys`],
/// [`Self::values`], [`Self::clear`], and [`Self::reset`] perform zero heap allocations.
#[derive(Debug, Clone)]
pub struct KvCache {
    n_layers: usize,
    max_ctx_len: usize,
    kv_dim: usize,
    layer_stride: usize,
    k: Vec<f32>,
    v: Vec<f32>,
}

impl KvCache {
    /// Allocates a zero-initialized KV-cache for `n_layers`, `max_ctx_len`, and `kv_dim`.
    pub fn new(n_layers: usize, max_ctx_len: usize, kv_dim: usize) -> Result<Self> {
        if n_layers == 0 {
            return Err(GgufError::InvalidArgument(
                "KvCache n_layers must be greater than 0".to_string(),
            ));
        }
        if max_ctx_len == 0 {
            return Err(GgufError::InvalidArgument(
                "KvCache max_ctx_len must be greater than 0".to_string(),
            ));
        }
        if kv_dim == 0 {
            return Err(GgufError::InvalidArgument(
                "KvCache kv_dim must be greater than 0".to_string(),
            ));
        }

        let layer_stride = max_ctx_len.checked_mul(kv_dim).ok_or_else(|| {
            GgufError::BoundsOverflow(format!(
                "KvCache layer stride overflows usize (max_ctx_len={max_ctx_len} x kv_dim={kv_dim})"
            ))
        })?;
        let total_elems = n_layers.checked_mul(layer_stride).ok_or_else(|| {
            GgufError::BoundsOverflow(format!(
                "KvCache element count overflows usize (n_layers={n_layers} x layer_stride={layer_stride})"
            ))
        })?;
        let single_bytes = total_elems.checked_mul(size_of::<f32>()).ok_or_else(|| {
            GgufError::BoundsOverflow(format!(
                "KvCache byte size overflows usize ({total_elems} f32 elements)"
            ))
        })?;
        if single_bytes > isize::MAX as usize || single_bytes.checked_mul(2).is_none() {
            return Err(GgufError::BoundsOverflow(format!(
                "KvCache buffer size ({single_bytes} bytes) exceeds isize::MAX"
            )));
        }

        let mut k = Vec::new();
        k.try_reserve_exact(total_elems).map_err(|err| {
            GgufError::BoundsOverflow(format!(
                "KvCache K allocation failed ({total_elems} f32 elements): {err}"
            ))
        })?;
        k.resize(total_elems, 0.0);

        let mut v = Vec::new();
        v.try_reserve_exact(total_elems).map_err(|err| {
            GgufError::BoundsOverflow(format!(
                "KvCache V allocation failed ({total_elems} f32 elements): {err}"
            ))
        })?;
        v.resize(total_elems, 0.0);

        Ok(Self {
            n_layers,
            max_ctx_len,
            kv_dim,
            layer_stride,
            k,
            v,
        })
    }

    /// Allocates a KV-cache sized from a validated [`ModelConfig`] and context limit.
    pub fn from_config(config: &ModelConfig, max_ctx_len: usize) -> Result<Self> {
        config.validate()?;
        Self::new(config.n_layers, max_ctx_len, config.kv_dim())
    }

    /// Number of transformer layers in this cache.
    pub const fn n_layers(&self) -> usize {
        self.n_layers
    }

    /// Maximum sequence length supported by this cache.
    pub const fn max_ctx_len(&self) -> usize {
        self.max_ctx_len
    }

    /// Width of each cached key or value vector (`n_kv_heads * head_dim`).
    pub const fn kv_dim(&self) -> usize {
        self.kv_dim
    }

    /// Total storage size in bytes across both K and V buffers.
    pub fn byte_len(&self) -> usize {
        (self.k.len() + self.v.len()) * size_of::<f32>()
    }

    /// Zeros all cached key and value entries in place without deallocating.
    pub fn clear(&mut self) {
        self.k.fill(0.0);
        self.v.fill(0.0);
    }

    /// Alias for [`Self::clear`] to reset the cache between independent sequences.
    pub fn reset(&mut self) {
        self.clear();
    }

    /// Stores key `k` and value `v` vectors at `(layer, pos)` with full bounds checking.
    pub fn store(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) -> Result<()> {
        if k.len() != self.kv_dim {
            return Err(GgufError::InvalidArgument(format!(
                "KvCache::store k length ({}) does not match kv_dim ({})",
                k.len(),
                self.kv_dim
            )));
        }
        if v.len() != self.kv_dim {
            return Err(GgufError::InvalidArgument(format!(
                "KvCache::store v length ({}) does not match kv_dim ({})",
                v.len(),
                self.kv_dim
            )));
        }
        let start = self.slot_offset(layer, pos)?;
        let end = start + self.kv_dim;
        self.k[start..end].copy_from_slice(k);
        self.v[start..end].copy_from_slice(v);
        Ok(())
    }

    /// Returns the cached key vector `[kv_dim]` for `(layer, pos)`.
    pub fn keys(&self, layer: usize, pos: usize) -> Result<&[f32]> {
        let start = self.slot_offset(layer, pos)?;
        Ok(&self.k[start..start + self.kv_dim])
    }

    /// Returns the cached value vector `[kv_dim]` for `(layer, pos)`.
    pub fn values(&self, layer: usize, pos: usize) -> Result<&[f32]> {
        let start = self.slot_offset(layer, pos)?;
        Ok(&self.v[start..start + self.kv_dim])
    }

    /// Returns the contiguous key slice covering positions `0..len` for `layer` (`[len * kv_dim]`).
    pub fn keys_range(&self, layer: usize, len: usize) -> Result<&[f32]> {
        let (start, end) = self.range_offsets(layer, len)?;
        Ok(&self.k[start..end])
    }

    /// Returns the contiguous value slice covering positions `0..len` for `layer` (`[len * kv_dim]`).
    pub fn values_range(&self, layer: usize, len: usize) -> Result<&[f32]> {
        let (start, end) = self.range_offsets(layer, len)?;
        Ok(&self.v[start..end])
    }

    #[inline]
    fn slot_offset(&self, layer: usize, pos: usize) -> Result<usize> {
        if layer >= self.n_layers {
            return Err(GgufError::InvalidArgument(format!(
                "KvCache layer index {layer} out of bounds (n_layers={})",
                self.n_layers
            )));
        }
        if pos >= self.max_ctx_len {
            return Err(GgufError::InvalidArgument(format!(
                "KvCache position {pos} out of bounds (max_ctx_len={})",
                self.max_ctx_len
            )));
        }
        Ok(layer * self.layer_stride + pos * self.kv_dim)
    }

    #[inline]
    fn range_offsets(&self, layer: usize, len: usize) -> Result<(usize, usize)> {
        if layer >= self.n_layers {
            return Err(GgufError::InvalidArgument(format!(
                "KvCache layer index {layer} out of bounds (n_layers={})",
                self.n_layers
            )));
        }
        if len > self.max_ctx_len {
            return Err(GgufError::InvalidArgument(format!(
                "KvCache range length {len} exceeds max_ctx_len ({})",
                self.max_ctx_len
            )));
        }
        let start = layer * self.layer_stride;
        let end = start + len * self.kv_dim;
        Ok((start, end))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stores_reads_ranges_and_clears_without_reallocation() {
        let mut cache = KvCache::new(2, 4, 3).expect("valid cache");
        assert_eq!(cache.n_layers(), 2);
        assert_eq!(cache.max_ctx_len(), 4);
        assert_eq!(cache.kv_dim(), 3);
        assert_eq!(cache.byte_len(), 2 * 2 * 4 * 3 * size_of::<f32>());

        let k_ptr = cache.k.as_ptr();
        let v_ptr = cache.v.as_ptr();

        cache
            .store(0, 0, &[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0])
            .unwrap();
        cache
            .store(0, 1, &[7.0, 8.0, 9.0], &[10.0, 11.0, 12.0])
            .unwrap();
        cache
            .store(1, 3, &[-1.0, -2.0, -3.0], &[-4.0, -5.0, -6.0])
            .unwrap();

        assert_eq!(cache.keys(0, 0).unwrap(), &[1.0, 2.0, 3.0]);
        assert_eq!(cache.values(0, 0).unwrap(), &[4.0, 5.0, 6.0]);
        assert_eq!(cache.keys(0, 1).unwrap(), &[7.0, 8.0, 9.0]);
        assert_eq!(cache.values(0, 1).unwrap(), &[10.0, 11.0, 12.0]);
        assert_eq!(cache.keys(1, 3).unwrap(), &[-1.0, -2.0, -3.0]);
        assert_eq!(cache.values(1, 3).unwrap(), &[-4.0, -5.0, -6.0]);

        // Contiguous range slice covers positions 0..2 cleanly.
        assert_eq!(
            cache.keys_range(0, 2).unwrap(),
            &[1.0, 2.0, 3.0, 7.0, 8.0, 9.0]
        );
        assert_eq!(
            cache.values_range(0, 2).unwrap(),
            &[4.0, 5.0, 6.0, 10.0, 11.0, 12.0]
        );
        assert_eq!(cache.keys_range(0, 0).unwrap(), &[] as &[f32]);

        // Unwritten slot remains zero.
        assert_eq!(cache.keys(1, 0).unwrap(), &[0.0, 0.0, 0.0]);

        // clear() and reset() zero contents in place with unchanged allocations.
        cache.clear();
        assert_eq!(cache.keys(0, 0).unwrap(), &[0.0, 0.0, 0.0]);
        assert_eq!(cache.values(1, 3).unwrap(), &[0.0, 0.0, 0.0]);
        assert_eq!(cache.k.as_ptr(), k_ptr);
        assert_eq!(cache.v.as_ptr(), v_ptr);

        cache
            .store(0, 2, &[9.0, 9.0, 9.0], &[8.0, 8.0, 8.0])
            .unwrap();
        cache.reset();
        assert_eq!(cache.keys(0, 2).unwrap(), &[0.0, 0.0, 0.0]);
        assert_eq!(cache.values(0, 2).unwrap(), &[0.0, 0.0, 0.0]);
        assert_eq!(cache.k.as_ptr(), k_ptr);
        assert_eq!(cache.v.as_ptr(), v_ptr);
    }

    #[test]
    fn rejects_invalid_dimensions_overflow_and_out_of_bounds() {
        assert!(matches!(
            KvCache::new(0, 4, 8),
            Err(GgufError::InvalidArgument(_))
        ));
        assert!(matches!(
            KvCache::new(2, 0, 8),
            Err(GgufError::InvalidArgument(_))
        ));
        assert!(matches!(
            KvCache::new(2, 4, 0),
            Err(GgufError::InvalidArgument(_))
        ));
        assert!(matches!(
            KvCache::new(usize::MAX, 4, 8),
            Err(GgufError::BoundsOverflow(_))
        ));
        assert!(matches!(
            KvCache::new(1, (isize::MAX as usize / size_of::<f32>()) + 1, 1),
            Err(GgufError::BoundsOverflow(_))
        ));

        let mut cache = KvCache::new(2, 4, 3).unwrap();
        assert!(matches!(
            cache.store(2, 0, &[0.0; 3], &[0.0; 3]),
            Err(GgufError::InvalidArgument(_))
        ));
        assert!(matches!(
            cache.store(0, 4, &[0.0; 3], &[0.0; 3]),
            Err(GgufError::InvalidArgument(_))
        ));
        assert!(matches!(
            cache.store(0, 0, &[0.0; 2], &[0.0; 3]),
            Err(GgufError::InvalidArgument(_))
        ));
        assert!(matches!(
            cache.store(0, 0, &[0.0; 3], &[0.0; 4]),
            Err(GgufError::InvalidArgument(_))
        ));
        assert!(matches!(
            cache.keys(2, 0),
            Err(GgufError::InvalidArgument(_))
        ));
        assert!(matches!(
            cache.values(0, 4),
            Err(GgufError::InvalidArgument(_))
        ));
        assert!(matches!(
            cache.keys_range(0, 5),
            Err(GgufError::InvalidArgument(_))
        ));
        assert!(matches!(
            cache.values_range(2, 1),
            Err(GgufError::InvalidArgument(_))
        ));
    }
}
