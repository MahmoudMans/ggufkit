//! Embedded pure-Rust BPE tokenizer loaded directly from GGUF metadata.
//!
//! Supports SentencePiece score-based BPE (`tokenizer.ggml.model = "llama"`),
//! with `<0xNN>` byte fallback and clean UTF-8 decoding.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use crate::error::{GgufError, Result};
use crate::gguf::{GgufFile, GgufValue};

/// SentencePiece word-boundary space marker (`U+2581`, Lower One Eighth Block).
pub const SENTENCEPIECE_SPACE: char = '\u{2581}';

/// Supported embedded GGUF tokenizer model families (`tokenizer.ggml.model`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TokenizerModel {
    /// SentencePiece score-based BPE (`"llama"`).
    SentencePiece,
}

impl TokenizerModel {
    /// Canonical GGUF metadata value for `tokenizer.ggml.model`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SentencePiece => "llama",
        }
    }
}

/// GGUF token type classification (`tokenizer.ggml.token_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TokenType {
    /// Unspecified token type (`0`).
    Undefined = 0,
    /// Standard vocabulary token (`1`).
    Normal = 1,
    /// Unknown / OOV fallback token (`2`).
    Unknown = 2,
    /// Control / special token such as BOS or EOS (`3`).
    Control = 3,
    /// User-defined token (`4`).
    UserDefined = 4,
    /// Unused placeholder vocabulary slot (`5`).
    Unused = 5,
    /// Single-byte fallback token such as `<0x0A>` (`6`).
    Byte = 6,
}

impl TokenType {
    /// Human-readable label for CLI debugging output.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Undefined => "undefined",
            Self::Normal => "normal",
            Self::Unknown => "unknown",
            Self::Control => "control",
            Self::UserDefined => "user_defined",
            Self::Unused => "unused",
            Self::Byte => "byte",
        }
    }

    fn from_gguf_int(val: i64) -> Result<Self> {
        match val {
            0 => Ok(Self::Undefined),
            1 => Ok(Self::Normal),
            2 => Ok(Self::Unknown),
            3 => Ok(Self::Control),
            4 => Ok(Self::UserDefined),
            5 => Ok(Self::Unused),
            6 => Ok(Self::Byte),
            other => Err(GgufError::Tokenizer(format!(
                "invalid tokenizer.ggml.token_type value: {other} (expected 0..=6)"
            ))),
        }
    }
}

/// Embedded GGUF tokenizer loaded directly from `tokenizer.ggml.*` metadata.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    model: TokenizerModel,
    tokens: Vec<String>,
    scores: Vec<f32>,
    token_types: Vec<TokenType>,
    bpe_token_to_id: HashMap<String, usize>,
    spm_byte_tokens: [Option<usize>; 256],
    bos_token_id: Option<usize>,
    eos_token_id: Option<usize>,
    unk_token_id: Option<usize>,
    add_bos_token: bool,
    add_space_prefix: bool,
}

impl Tokenizer {
    /// Loads and validates the embedded tokenizer from a parsed [`GgufFile`].
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let model_name = gguf.metadata_str("tokenizer.ggml.model")?;
        let model = match model_name {
            "llama" => TokenizerModel::SentencePiece,
            "gpt2" => {
                return Err(GgufError::NotYetImplemented(
                    "gpt2 byte-level BPE tokenizer",
                ));
            }
            other => {
                return Err(GgufError::Tokenizer(format!(
                    "unsupported tokenizer.ggml.model: '{other}' (expected \"llama\" or \"gpt2\")"
                )));
            }
        };

        let tokens = read_required_string_array(gguf, "tokenizer.ggml.tokens")?;
        if tokens.is_empty() {
            return Err(GgufError::Tokenizer(
                "tokenizer.ggml.tokens must not be empty".to_string(),
            ));
        }
        let vocab_size = tokens.len();

        let bos_token_id = read_optional_token_id(gguf, "tokenizer.ggml.bos_token_id", vocab_size)?;
        let eos_token_id = read_optional_token_id(gguf, "tokenizer.ggml.eos_token_id", vocab_size)?;
        let unk_token_id =
            read_optional_token_id(gguf, "tokenizer.ggml.unknown_token_id", vocab_size)?;

        let add_bos_token = match read_optional_bool(gguf, "tokenizer.ggml.add_bos_token")? {
            Some(flag) => flag,
            None => matches!(model, TokenizerModel::SentencePiece) && bos_token_id.is_some(),
        };
        let add_space_prefix = match read_optional_bool(gguf, "tokenizer.ggml.add_space_prefix")? {
            Some(flag) => flag,
            None => matches!(model, TokenizerModel::SentencePiece),
        };

        let scores = match gguf.get_metadata("tokenizer.ggml.scores") {
            Some(val) => {
                let arr = val
                    .as_f32_array()
                    .ok_or_else(|| GgufError::InvalidMetadataType {
                        key: "tokenizer.ggml.scores".to_string(),
                        expected: "ARRAY<FLOAT32>",
                        actual: val.value_type().to_string(),
                    })?;
                if arr.len() != vocab_size {
                    return Err(GgufError::Tokenizer(format!(
                        "tokenizer.ggml.scores length ({}) does not match vocab size ({vocab_size})",
                        arr.len()
                    )));
                }
                if arr.iter().any(|s| s.is_nan()) {
                    return Err(GgufError::Tokenizer(
                        "tokenizer.ggml.scores contains NaN".to_string(),
                    ));
                }
                arr
            }
            None => vec![0.0_f32; vocab_size],
        };

        // Validate optional `tokenizer.ggml.merges` type if present.
        if let Some(val) = gguf.get_metadata("tokenizer.ggml.merges") {
            if val.as_string_array().is_none() {
                return Err(GgufError::InvalidMetadataType {
                    key: "tokenizer.ggml.merges".to_string(),
                    expected: "ARRAY<STRING>",
                    actual: val.value_type().to_string(),
                });
            }
        }

        let token_types = match gguf.get_metadata("tokenizer.ggml.token_type") {
            Some(val) => {
                let items = val
                    .as_array()
                    .ok_or_else(|| GgufError::InvalidMetadataType {
                        key: "tokenizer.ggml.token_type".to_string(),
                        expected: "ARRAY<INT32>",
                        actual: val.value_type().to_string(),
                    })?;
                if items.len() != vocab_size {
                    return Err(GgufError::Tokenizer(format!(
                        "tokenizer.ggml.token_type length ({}) does not match vocab size ({vocab_size})",
                        items.len()
                    )));
                }
                let mut parsed = Vec::with_capacity(vocab_size);
                for item in items {
                    let raw = match item {
                        GgufValue::Int32(v) => i64::from(*v),
                        GgufValue::Uint32(v) => i64::from(*v),
                        GgufValue::Int8(v) => i64::from(*v),
                        GgufValue::Uint8(v) => i64::from(*v),
                        other => {
                            return Err(GgufError::InvalidMetadataType {
                                key: "tokenizer.ggml.token_type".to_string(),
                                expected: "ARRAY<INT32>",
                                actual: format!("ARRAY<{}>", other.value_type()),
                            });
                        }
                    };
                    parsed.push(TokenType::from_gguf_int(raw)?);
                }
                parsed
            }
            None => {
                infer_default_token_types(&tokens, model, bos_token_id, eos_token_id, unk_token_id)
            }
        };

        let mut spm_byte_tokens = [None; 256];
        // Prefer explicitly typed `TokenType::Byte` entries first.
        for (id, (piece, &tt)) in tokens.iter().zip(token_types.iter()).enumerate() {
            if tt == TokenType::Byte {
                if let Some(byte) = parse_spm_byte_token(piece) {
                    spm_byte_tokens[byte as usize].get_or_insert(id);
                }
            }
        }
        // Fallback: if any `<0xNN>` byte slot is unset and token_type was not explicitly Byte.
        for (id, (piece, &tt)) in tokens.iter().zip(token_types.iter()).enumerate() {
            if !matches!(tt, TokenType::Control | TokenType::Unused) {
                if let Some(byte) = parse_spm_byte_token(piece) {
                    spm_byte_tokens[byte as usize].get_or_insert(id);
                }
            }
        }

        // Build BPE vocabulary lookup excluding Control, Unused, and Byte tokens so normal text
        // never merges into control tokens or `<0xNN>` byte fallbacks.
        let mut bpe_token_to_id = HashMap::with_capacity(vocab_size);
        for (id, (piece, &tt)) in tokens.iter().zip(token_types.iter()).enumerate() {
            if matches!(
                tt,
                TokenType::Normal | TokenType::UserDefined | TokenType::Undefined
            ) {
                bpe_token_to_id.entry(piece.clone()).or_insert(id);
            }
        }

        Ok(Self {
            model,
            tokens,
            scores,
            token_types,
            bpe_token_to_id,
            spm_byte_tokens,
            bos_token_id,
            eos_token_id,
            unk_token_id,
            add_bos_token,
            add_space_prefix,
        })
    }

    /// Returns the tokenizer model family (`SentencePiece`).
    pub const fn model(&self) -> TokenizerModel {
        self.model
    }

    /// Returns the total vocabulary size.
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// Returns the beginning-of-sequence token ID, if configured.
    pub const fn bos_token_id(&self) -> Option<usize> {
        self.bos_token_id
    }

    /// Returns the end-of-sequence token ID, if configured.
    pub const fn eos_token_id(&self) -> Option<usize> {
        self.eos_token_id
    }

    /// Returns the unknown token ID, if configured.
    pub const fn unk_token_id(&self) -> Option<usize> {
        self.unk_token_id
    }

    /// Returns whether this model's metadata requests prepending BOS by default.
    pub const fn add_bos_token(&self) -> bool {
        self.add_bos_token
    }

    /// Returns whether SentencePiece prepends a dummy space (`▁`) before encoding.
    pub const fn add_space_prefix(&self) -> bool {
        self.add_space_prefix
    }

    /// Returns the raw vocabulary piece string for `token_id`, if in bounds.
    pub fn token_piece(&self, token_id: usize) -> Option<&str> {
        self.tokens.get(token_id).map(String::as_str)
    }

    /// Returns the [`TokenType`] for `token_id`, if in bounds.
    pub fn token_type(&self, token_id: usize) -> Option<TokenType> {
        self.token_types.get(token_id).copied()
    }

    /// Returns the SentencePiece merge score for `token_id`, if in bounds.
    pub fn token_score(&self, token_id: usize) -> Option<f32> {
        self.scores.get(token_id).copied()
    }

    /// Encodes `text` into token IDs, optionally prepending `bos_token_id` when `add_bos` is true.
    pub fn encode(&self, text: &str, add_bos: bool) -> Result<Vec<usize>> {
        let mut out = Vec::new();
        if add_bos {
            if let Some(bos) = self.bos_token_id {
                out.push(bos);
            }
        }
        if text.is_empty() {
            return Ok(out);
        }

        match self.model {
            TokenizerModel::SentencePiece => self.encode_sentencepiece(text, &mut out)?,
        }
        Ok(out)
    }

    /// Decodes a sequence of token IDs into a UTF-8 string.
    ///
    /// Skips control/unused tokens, reverses `▁` space markers and `<0xNN>` byte fallbacks,
    /// strips a single leading SentencePiece dummy space when `add_space_prefix` is enabled,
    /// and replaces any invalid byte sequences with `U+FFFD`.
    pub fn decode(&self, tokens: &[usize]) -> Result<String> {
        let mut raw_bytes = Vec::new();
        let mut strip_dummy_space = false;
        let mut seen_non_control = false;

        for &token_id in tokens {
            let tt = self.token_type(token_id).ok_or_else(|| {
                GgufError::Tokenizer(format!(
                    "token_id {token_id} out of bounds for vocab size {}",
                    self.vocab_size()
                ))
            })?;
            if matches!(tt, TokenType::Control | TokenType::Unused) {
                continue;
            }
            if !seen_non_control {
                seen_non_control = true;
                if self.model == TokenizerModel::SentencePiece
                    && self.add_space_prefix
                    && tt != TokenType::Byte
                    && self.tokens[token_id].starts_with(SENTENCEPIECE_SPACE)
                {
                    strip_dummy_space = true;
                }
            }
            self.append_token_bytes(token_id, &mut raw_bytes)?;
        }

        let start = if strip_dummy_space && raw_bytes.first() == Some(&b' ') {
            1
        } else {
            0
        };
        Ok(String::from_utf8_lossy(&raw_bytes[start..]).into_owned())
    }

    /// Appends the raw decoded bytes for a single token into `dst`.
    ///
    /// Control and unused tokens emit zero bytes.
    pub(crate) fn append_token_bytes(&self, token_id: usize, dst: &mut Vec<u8>) -> Result<()> {
        let piece = self.tokens.get(token_id).ok_or_else(|| {
            GgufError::Tokenizer(format!(
                "token_id {token_id} out of bounds for vocab size {}",
                self.vocab_size()
            ))
        })?;
        let tt = self.token_types[token_id];
        if matches!(tt, TokenType::Control | TokenType::Unused) {
            return Ok(());
        }

        match self.model {
            TokenizerModel::SentencePiece => {
                if tt == TokenType::Byte {
                    if let Some(byte) = parse_spm_byte_token(piece) {
                        dst.push(byte);
                        return Ok(());
                    }
                }
                for ch in piece.chars() {
                    if ch == SENTENCEPIECE_SPACE {
                        dst.push(b' ');
                    } else {
                        let mut buf = [0u8; 4];
                        dst.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
            }
        }
        Ok(())
    }

    fn encode_sentencepiece(&self, text: &str, out: &mut Vec<usize>) -> Result<()> {
        let mut escaped = String::with_capacity(text.len() + 3);
        if self.add_space_prefix {
            escaped.push(SENTENCEPIECE_SPACE);
        }
        for ch in text.chars() {
            if ch == ' ' {
                escaped.push(SENTENCEPIECE_SPACE);
            } else {
                escaped.push(ch);
            }
        }

        // Build doubly-linked symbol list initialized with one symbol per UTF-8 codepoint.
        let mut symbols: Vec<Symbol> = Vec::with_capacity(escaped.chars().count());
        for (byte_idx, ch) in escaped.char_indices() {
            let idx = symbols.len();
            symbols.push(Symbol {
                start: byte_idx,
                len: ch.len_utf8(),
                prev: idx.checked_sub(1),
                next: None,
            });
            if idx > 0 {
                symbols[idx - 1].next = Some(idx);
            }
        }

        if symbols.is_empty() {
            return Ok(());
        }

        let mut queue: BinaryHeap<SpmBigram> = BinaryHeap::new();
        for i in 0..symbols.len().saturating_sub(1) {
            self.try_push_spm_bigram(&escaped, &symbols, i, i + 1, &mut queue);
        }

        while let Some(bigram) = queue.pop() {
            let left_sym = symbols[bigram.left];
            let right_sym = symbols[bigram.right];
            if left_sym.len == 0
                || right_sym.len == 0
                || left_sym.next != Some(bigram.right)
                || left_sym.len + right_sym.len != bigram.size
            {
                continue;
            }

            // Merge `right` into `left`.
            let merged_next = right_sym.next;
            symbols[bigram.left].len += right_sym.len;
            symbols[bigram.left].next = merged_next;
            symbols[bigram.right].len = 0;
            if let Some(next_idx) = merged_next {
                symbols[next_idx].prev = Some(bigram.left);
            }

            // Enqueue newly formed adjacent bigrams.
            if let Some(prev_idx) = symbols[bigram.left].prev {
                self.try_push_spm_bigram(&escaped, &symbols, prev_idx, bigram.left, &mut queue);
            }
            if let Some(next_idx) = merged_next {
                self.try_push_spm_bigram(&escaped, &symbols, bigram.left, next_idx, &mut queue);
            }
        }

        // Walk surviving symbols and emit token IDs (falling back to `<0xNN>` byte tokens).
        let mut cursor = Some(0usize);
        while let Some(idx) = cursor {
            let sym = symbols[idx];
            cursor = sym.next;
            if sym.len == 0 {
                continue;
            }
            let slice = &escaped[sym.start..sym.start + sym.len];
            if let Some(&id) = self.bpe_token_to_id.get(slice) {
                out.push(id);
            } else {
                for &byte in slice.as_bytes() {
                    if let Some(byte_id) = self.spm_byte_tokens[byte as usize] {
                        out.push(byte_id);
                    } else if let Some(unk_id) = self.unk_token_id {
                        out.push(unk_id);
                    } else {
                        return Err(GgufError::Tokenizer(format!(
                            "no vocabulary token or <0x{byte:02X}> byte fallback for symbol {slice:?}"
                        )));
                    }
                }
            }
        }

        Ok(())
    }

    fn try_push_spm_bigram(
        &self,
        escaped: &str,
        symbols: &[Symbol],
        left: usize,
        right: usize,
        queue: &mut BinaryHeap<SpmBigram>,
    ) {
        let l = symbols[left];
        let r = symbols[right];
        if l.len == 0 || r.len == 0 {
            return;
        }
        let size = l.len + r.len;
        let combined = &escaped[l.start..l.start + size];
        if let Some(&token_id) = self.bpe_token_to_id.get(combined) {
            queue.push(SpmBigram {
                left,
                right,
                score: self.scores[token_id],
                size,
            });
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Symbol {
    start: usize,
    len: usize,
    prev: Option<usize>,
    next: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
struct SpmBigram {
    left: usize,
    right: usize,
    score: f32,
    size: usize,
}

impl PartialEq for SpmBigram {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for SpmBigram {}

impl PartialOrd for SpmBigram {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SpmBigram {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.left.cmp(&self.left))
            .then_with(|| other.right.cmp(&self.right))
            .then_with(|| self.size.cmp(&other.size))
    }
}

/// Parses a SentencePiece byte fallback piece of exact form `<0xNN>` (case-insensitive hex).
pub fn parse_spm_byte_token(piece: &str) -> Option<u8> {
    let bytes = piece.as_bytes();
    if bytes.len() != 6 || &bytes[..3] != b"<0x" || bytes[5] != b'>' {
        return None;
    }
    let hi = hex_nibble(bytes[3])?;
    let lo = hex_nibble(bytes[4])?;
    Some((hi << 4) | lo)
}

const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'A'..=b'F' => Some(b - b'A' + 10),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    }
}

fn infer_default_token_types(
    tokens: &[String],
    model: TokenizerModel,
    bos_token_id: Option<usize>,
    eos_token_id: Option<usize>,
    unk_token_id: Option<usize>,
) -> Vec<TokenType> {
    tokens
        .iter()
        .enumerate()
        .map(|(id, piece)| {
            if Some(id) == bos_token_id || Some(id) == eos_token_id {
                TokenType::Control
            } else if Some(id) == unk_token_id {
                TokenType::Unknown
            } else if model == TokenizerModel::SentencePiece
                && parse_spm_byte_token(piece).is_some()
            {
                TokenType::Byte
            } else {
                TokenType::Normal
            }
        })
        .collect()
}

fn read_required_string_array(gguf: &GgufFile, key: &str) -> Result<Vec<String>> {
    let val = gguf
        .get_metadata(key)
        .ok_or_else(|| GgufError::MissingMetadata(key.to_string()))?;
    let items = val
        .as_string_array()
        .ok_or_else(|| GgufError::InvalidMetadataType {
            key: key.to_string(),
            expected: "ARRAY<STRING>",
            actual: val.value_type().to_string(),
        })?;
    Ok(items.into_iter().map(str::to_string).collect())
}

fn read_optional_token_id(gguf: &GgufFile, key: &str, vocab_size: usize) -> Result<Option<usize>> {
    let Some(val) = gguf.get_metadata(key) else {
        return Ok(None);
    };
    let id = val
        .as_usize()
        .ok_or_else(|| GgufError::InvalidMetadataType {
            key: key.to_string(),
            expected: "unsigned integer",
            actual: val.value_type().to_string(),
        })?;
    if id >= vocab_size {
        return Err(GgufError::Tokenizer(format!(
            "{key} ({id}) is out of bounds for vocab size {vocab_size}"
        )));
    }
    Ok(Some(id))
}

fn read_optional_bool(gguf: &GgufFile, key: &str) -> Result<Option<bool>> {
    let Some(val) = gguf.get_metadata(key) else {
        return Ok(None);
    };
    val.as_bool()
        .map(Some)
        .ok_or_else(|| GgufError::InvalidMetadataType {
            key: key.to_string(),
            expected: "BOOL",
            actual: val.value_type().to_string(),
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgufValueType, DEFAULT_ALIGNMENT, GGUF_MAGIC};

    fn write_string(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn write_value(buf: &mut Vec<u8>, value: &GgufValue) {
        match value {
            GgufValue::Uint32(v) => buf.extend_from_slice(&v.to_le_bytes()),
            GgufValue::Int32(v) => buf.extend_from_slice(&v.to_le_bytes()),
            GgufValue::Float32(v) => buf.extend_from_slice(&v.to_le_bytes()),
            GgufValue::Bool(v) => buf.push(u8::from(*v)),
            GgufValue::String(s) => write_string(buf, s),
            GgufValue::Array(items) => {
                let et = items
                    .first()
                    .map(GgufValue::value_type)
                    .unwrap_or(GgufValueType::Uint32);
                buf.extend_from_slice(&(et as u32).to_le_bytes());
                buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
                for item in items {
                    write_value(buf, item);
                }
            }
            _ => panic!("unsupported test value type"),
        }
    }

    fn build_gguf_with_kvs(kvs: Vec<(&str, GgufValue)>) -> GgufFile {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, v) in &kvs {
            write_string(&mut buf, k);
            buf.extend_from_slice(&(v.value_type() as u32).to_le_bytes());
            write_value(&mut buf, v);
        }
        let aligned = (buf.len() + DEFAULT_ALIGNMENT - 1) & !(DEFAULT_ALIGNMENT - 1);
        buf.resize(aligned, 0);
        GgufFile::from_bytes(buf).expect("test gguf should parse")
    }

    fn build_spm_tokenizer(extra: &[(&str, f32)], add_space_prefix: bool) -> Tokenizer {
        let mut tokens = Vec::new();
        let mut scores = Vec::new();
        let mut types = Vec::new();

        // 0: <unk>, 1: <s>, 2: </s>
        for (tok, tt) in [("<unk>", 2), ("<s>", 3), ("</s>", 3)] {
            tokens.push(GgufValue::String(tok.to_string()));
            scores.push(GgufValue::Float32(0.0));
            types.push(GgufValue::Int32(tt));
        }

        // 3..259: <0x00>..=<0xFF> byte tokens
        for b in 0u8..=255 {
            tokens.push(GgufValue::String(format!("<0x{b:02X}>")));
            scores.push(GgufValue::Float32(0.0));
            types.push(GgufValue::Int32(6));
        }

        // Single-char normal tokens: ▁ and printable ASCII
        tokens.push(GgufValue::String(SENTENCEPIECE_SPACE.to_string()));
        scores.push(GgufValue::Float32(-10.0));
        types.push(GgufValue::Int32(1));
        for b in 0x21u8..=0x7Eu8 {
            tokens.push(GgufValue::String((b as char).to_string()));
            scores.push(GgufValue::Float32(-10.0));
            types.push(GgufValue::Int32(1));
        }

        for &(piece, score) in extra {
            tokens.push(GgufValue::String(piece.to_string()));
            scores.push(GgufValue::Float32(score));
            types.push(GgufValue::Int32(1));
        }

        let gguf = build_gguf_with_kvs(vec![
            ("tokenizer.ggml.model", GgufValue::String("llama".into())),
            ("tokenizer.ggml.tokens", GgufValue::Array(tokens)),
            ("tokenizer.ggml.scores", GgufValue::Array(scores)),
            ("tokenizer.ggml.token_type", GgufValue::Array(types)),
            ("tokenizer.ggml.unknown_token_id", GgufValue::Uint32(0)),
            ("tokenizer.ggml.bos_token_id", GgufValue::Uint32(1)),
            ("tokenizer.ggml.eos_token_id", GgufValue::Uint32(2)),
            ("tokenizer.ggml.add_bos_token", GgufValue::Bool(true)),
            (
                "tokenizer.ggml.add_space_prefix",
                GgufValue::Bool(add_space_prefix),
            ),
        ]);
        Tokenizer::from_gguf(&gguf).expect("spm tokenizer should load")
    }

    #[test]
    fn sentencepiece_merges_highest_score_first_and_round_trips_spaces_and_emojis() {
        let tok = build_spm_tokenizer(
            &[
                ("▁h", -2.0),
                ("▁he", -1.5),
                ("▁hel", -1.2),
                ("▁hell", -1.1),
                ("▁hello", -0.5),
                ("▁w", -2.5),
                ("▁wo", -2.0),
                ("▁wor", -1.8),
                ("▁worl", -1.4),
                ("▁world", -0.6),
                // Score ordering check: "bc" (-0.2) beats "ab" (-1.0)
                ("ab", -1.0),
                ("bc", -0.2),
            ],
            true,
        );

        let ids = tok.encode("hello world!", true).unwrap();
        let pieces: Vec<&str> = ids.iter().map(|&id| tok.token_piece(id).unwrap()).collect();
        assert_eq!(pieces, vec!["<s>", "▁hello", "▁world", "!"]);
        assert_eq!(tok.decode(&ids).unwrap(), "hello world!");

        // Score priority test: on "abc", "bc" (-0.2) merges before "ab" (-1.0).
        let abc_ids = tok.encode("abc", false).unwrap();
        let abc_pieces: Vec<&str> = abc_ids
            .iter()
            .map(|&id| tok.token_piece(id).unwrap())
            .collect();
        assert_eq!(abc_pieces, vec!["▁", "a", "bc"]);
        assert_eq!(tok.decode(&abc_ids).unwrap(), "abc");

        // Emoji falls back to <0xNN> byte tokens and decodes back losslessly.
        let emoji_ids = tok.encode("hello 🚀!", false).unwrap();
        let emoji_pieces: Vec<&str> = emoji_ids
            .iter()
            .map(|&id| tok.token_piece(id).unwrap())
            .collect();
        assert_eq!(
            emoji_pieces,
            vec!["▁hello", "▁", "<0xF0>", "<0x9F>", "<0x9A>", "<0x80>", "!"]
        );
        assert_eq!(tok.decode(&emoji_ids).unwrap(), "hello 🚀!");

        // Literal "<0x41>" must NOT merge into byte token <0x41> ('A').
        let literal_ids = tok.encode("<0x41>", false).unwrap();
        assert_eq!(tok.decode(&literal_ids).unwrap(), "<0x41>");
    }

    #[test]
    fn sentencepiece_handles_empty_ties_and_malformed_metadata() {
        let tok = build_spm_tokenizer(&[("aa", -0.5)], false);
        assert_eq!(tok.encode("", false).unwrap(), Vec::<usize>::new());
        assert_eq!(tok.encode("", true).unwrap(), vec![1]);
        assert_eq!(tok.decode(&[1, 2]).unwrap(), "");

        // Tie-breaking on "aaa": leftmost pair (0, 1) merges first -> ["aa", "a"].
        let aaa = tok.encode("aaa", false).unwrap();
        let aaa_pieces: Vec<&str> = aaa.iter().map(|&id| tok.token_piece(id).unwrap()).collect();
        assert_eq!(aaa_pieces, vec!["aa", "a"]);

        // Reject out-of-bounds bos_token_id and NaN scores.
        let bad_bos = build_gguf_with_kvs(vec![
            ("tokenizer.ggml.model", GgufValue::String("llama".into())),
            (
                "tokenizer.ggml.tokens",
                GgufValue::Array(vec![GgufValue::String("a".into())]),
            ),
            ("tokenizer.ggml.bos_token_id", GgufValue::Uint32(5)),
        ]);
        assert!(matches!(
            Tokenizer::from_gguf(&bad_bos),
            Err(GgufError::Tokenizer(_))
        ));

        let nan_scores = build_gguf_with_kvs(vec![
            ("tokenizer.ggml.model", GgufValue::String("llama".into())),
            (
                "tokenizer.ggml.tokens",
                GgufValue::Array(vec![GgufValue::String("a".into())]),
            ),
            (
                "tokenizer.ggml.scores",
                GgufValue::Array(vec![GgufValue::Float32(f32::NAN)]),
            ),
        ]);
        assert!(matches!(
            Tokenizer::from_gguf(&nan_scores),
            Err(GgufError::Tokenizer(_))
        ));
    }
}
