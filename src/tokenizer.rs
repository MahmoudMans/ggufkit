//! Embedded pure-Rust BPE tokenizer loaded directly from GGUF metadata.
//!
//! Supports both:
//! - SentencePiece score-based BPE (`tokenizer.ggml.model = "llama"`) with `▁` space markers
//!   and `<0xNN>` byte fallbacks.
//! - GPT-2 / Qwen byte-level merge-rank BPE (`tokenizer.ggml.model = "gpt2"`) with the
//!   standard reversible 256-byte Unicode mapping and lowest-rank-first `merges`.
//!
//! Also provides [`StreamingDecoder`] for incremental UTF-8 streaming across multi-byte
//! codepoints split across consecutive tokens.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use crate::error::{GgufError, Result};
use crate::gguf::{GgufFile, GgufValue};

/// SentencePiece word-boundary space marker (`U+2581`, Lower One Eighth Block).
pub const SENTENCEPIECE_SPACE: char = '\u{2581}';

/// Standard GPT-2 / Qwen reversible 256-byte to Unicode scalar lookup table.
const GPT2_BYTE_TO_CHAR: [char; 256] = build_gpt2_byte_to_char();

/// Inverse lookup table from GPT-2 Unicode codepoint (`0..324`) back to raw byte.
const GPT2_CHAR_TO_BYTE: [Option<u8>; 324] = build_gpt2_char_to_byte();

const fn build_gpt2_byte_to_char() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut extra: u32 = 0;
    let mut b: u32 = 0;
    while b < 256 {
        let cp = if (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF)
        {
            b
        } else {
            let v = 256 + extra;
            extra += 1;
            v
        };
        table[b as usize] = match char::from_u32(cp) {
            Some(ch) => ch,
            None => unreachable!(),
        };
        b += 1;
    }
    table
}

const fn build_gpt2_char_to_byte() -> [Option<u8>; 324] {
    let forward = build_gpt2_byte_to_char();
    let mut inv = [None; 324];
    let mut b = 0usize;
    while b < 256 {
        inv[forward[b] as usize] = Some(b as u8);
        b += 1;
    }
    inv
}

/// Maps a single raw byte (`0x00..=0xFF`) to its standard GPT-2 / Qwen Unicode character.
///
/// Notable mappings:
/// - `0x20` (`' '`) -> `'Ġ'` (`U+0120`)
/// - `0x0A` (`'\n'`) -> `'Ċ'` (`U+010A`)
/// - Printable ASCII `0x21..=0x7E` -> itself
#[inline]
pub const fn gpt2_byte_to_char(byte: u8) -> char {
    GPT2_BYTE_TO_CHAR[byte as usize]
}

/// Maps a GPT-2 / Qwen Unicode character back to its original raw byte, if it belongs
/// to the standard 256-entry byte-level BPE alphabet.
#[inline]
pub const fn gpt2_char_to_byte(ch: char) -> Option<u8> {
    let cp = ch as usize;
    if cp < GPT2_CHAR_TO_BYTE.len() {
        GPT2_CHAR_TO_BYTE[cp]
    } else {
        None
    }
}

/// Encodes an arbitrary byte slice into its GPT-2 / Qwen byte-level Unicode string.
pub fn gpt2_bytes_to_unicode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().saturating_mul(2));
    for &b in bytes {
        out.push(gpt2_byte_to_char(b));
    }
    out
}

/// Decodes a GPT-2 / Qwen byte-level Unicode string back into raw bytes.
///
/// Any character outside the 256-entry GPT-2 alphabet (for example in custom/user-defined
/// tokens) is appended directly as its UTF-8 bytes.
pub fn gpt2_unicode_to_bytes(text: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len());
    append_gpt2_unicode_bytes(text, &mut out);
    out
}

fn append_gpt2_unicode_bytes(text: &str, dst: &mut Vec<u8>) {
    for ch in text.chars() {
        if let Some(byte) = gpt2_char_to_byte(ch) {
            dst.push(byte);
        } else {
            let mut buf = [0u8; 4];
            dst.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
    }
}

/// Supported embedded GGUF tokenizer model families (`tokenizer.ggml.model`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TokenizerModel {
    /// SentencePiece score-based BPE (`"llama"`).
    SentencePiece,
    /// GPT-2 / Qwen / SmolLM2 byte-level merge-rank BPE (`"gpt2"`).
    Gpt2,
}

impl TokenizerModel {
    /// Canonical GGUF metadata value for `tokenizer.ggml.model`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SentencePiece => "llama",
            Self::Gpt2 => "gpt2",
        }
    }
}

/// Optional GPT-2/Qwen pre-tokenization mode derived from `tokenizer.ggml.pre`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Gpt2PreTokenizer {
    /// No pre-tokenization: run byte-level BPE over the entire input directly.
    None,
    /// GPT-2 style splitting (`'s|...| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`).
    Gpt2,
    /// SmolLM / SmolLM2 splitting: isolate single digits `\p{N}` then apply GPT-2 rules.
    SmolLm,
    /// Qwen2 splitting (`(?i:'s|...)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|...`).
    Qwen2,
    /// Llama-3 BPE style splitting (same as Qwen2 with up to 3 digits `\p{N}{1,3}`).
    Llama3,
}

impl Gpt2PreTokenizer {
    fn from_pre_key(pre: Option<&str>) -> Self {
        match pre {
            Some("qwen2") => Self::Qwen2,
            Some("smollm" | "smollm2") => Self::SmolLm,
            Some("llama-bpe" | "llama3" | "llama-v3") => Self::Llama3,
            Some("gpt-2" | "gpt2" | "default") => Self::Gpt2,
            _ => Self::None,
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
    gpt2_pre: Gpt2PreTokenizer,
    tokens: Vec<String>,
    scores: Vec<f32>,
    merges: HashMap<String, usize>,
    token_types: Vec<TokenType>,
    bpe_token_to_id: HashMap<String, usize>,
    spm_byte_tokens: [Option<usize>; 256],
    bos_token_id: Option<usize>,
    eos_token_id: Option<usize>,
    unk_token_id: Option<usize>,
    add_bos_token: bool,
    add_eos_token: bool,
    add_space_prefix: bool,
}

impl Tokenizer {
    /// Loads and validates the embedded tokenizer from a parsed [`GgufFile`].
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let model_name = gguf.metadata_str("tokenizer.ggml.model")?;
        let model = match model_name {
            "llama" => TokenizerModel::SentencePiece,
            "gpt2" => TokenizerModel::Gpt2,
            other => {
                return Err(GgufError::Tokenizer(format!(
                    "unsupported tokenizer.ggml.model: '{other}' (expected \"llama\" or \"gpt2\")"
                )));
            }
        };

        let pre_str = match gguf.get_metadata("tokenizer.ggml.pre") {
            Some(val) => Some(val.as_str().ok_or_else(|| GgufError::InvalidMetadataType {
                key: "tokenizer.ggml.pre".to_string(),
                expected: "STRING",
                actual: val.value_type().to_string(),
            })?),
            None => None,
        };
        let gpt2_pre = if model == TokenizerModel::Gpt2 {
            Gpt2PreTokenizer::from_pre_key(pre_str)
        } else {
            Gpt2PreTokenizer::None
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
        let add_eos_token =
            read_optional_bool(gguf, "tokenizer.ggml.add_eos_token")?.unwrap_or(false);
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

        let raw_merges = match gguf.get_metadata("tokenizer.ggml.merges") {
            Some(val) => {
                let arr = val
                    .as_string_array()
                    .ok_or_else(|| GgufError::InvalidMetadataType {
                        key: "tokenizer.ggml.merges".to_string(),
                        expected: "ARRAY<STRING>",
                        actual: val.value_type().to_string(),
                    })?;
                arr.into_iter().map(str::to_string).collect::<Vec<_>>()
            }
            None => Vec::new(),
        };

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
                        GgufValue::Int8(v) => i64::from(*v),
                        GgufValue::Uint8(v) => i64::from(*v),
                        GgufValue::Int16(v) => i64::from(*v),
                        GgufValue::Uint16(v) => i64::from(*v),
                        GgufValue::Int32(v) => i64::from(*v),
                        GgufValue::Uint32(v) => i64::from(*v),
                        GgufValue::Int64(v) => *v,
                        GgufValue::Uint64(v) => i64::try_from(*v).map_err(|_| {
                            GgufError::Tokenizer(format!(
                                "invalid tokenizer.ggml.token_type value: {v} (expected 0..=6)"
                            ))
                        })?,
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
        if model == TokenizerModel::SentencePiece {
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
        }

        // Build BPE vocabulary lookup excluding Control, Unused, and active SentencePiece
        // `<0xNN>` byte-fallback tokens so normal text never merges into control or byte tokens.
        let mut bpe_token_to_id = HashMap::with_capacity(vocab_size);
        for (id, (piece, &tt)) in tokens.iter().zip(token_types.iter()).enumerate() {
            let is_spm_byte_fallback = model == TokenizerModel::SentencePiece
                && (tt == TokenType::Byte
                    || parse_spm_byte_token(piece)
                        .is_some_and(|b| spm_byte_tokens[b as usize] == Some(id)));
            if matches!(
                tt,
                TokenType::Normal | TokenType::UserDefined | TokenType::Undefined
            ) && !is_spm_byte_fallback
            {
                bpe_token_to_id.entry(piece.clone()).or_insert(id);
            }
        }

        // Build GPT-2 merge-rank lookup (lowest rank = highest merge priority).
        let mut merges = HashMap::new();
        if model == TokenizerModel::Gpt2 && !raw_merges.is_empty() {
            merges.reserve(raw_merges.len());
            let mut merged_buf = String::new();
            for (rank, entry) in raw_merges.into_iter().enumerate() {
                let Some((left, right)) = entry.split_once(' ') else {
                    return Err(GgufError::Tokenizer(format!(
                        "invalid tokenizer.ggml.merges entry at index {rank}: {entry:?} (expected \"<left> <right>\")"
                    )));
                };
                if left.is_empty() || right.is_empty() || right.contains(' ') {
                    return Err(GgufError::Tokenizer(format!(
                        "invalid tokenizer.ggml.merges entry at index {rank}: {entry:?} (expected exactly two space-separated non-empty tokens)"
                    )));
                }
                merged_buf.clear();
                merged_buf.push_str(left);
                merged_buf.push_str(right);
                if bpe_token_to_id.contains_key(&merged_buf) {
                    merges.entry(entry).or_insert(rank);
                }
            }
        }

        Ok(Self {
            model,
            gpt2_pre,
            tokens,
            scores,
            merges,
            token_types,
            bpe_token_to_id,
            spm_byte_tokens,
            bos_token_id,
            eos_token_id,
            unk_token_id,
            add_bos_token,
            add_eos_token,
            add_space_prefix,
        })
    }

    /// Returns the tokenizer model family (`SentencePiece` or `Gpt2`).
    pub const fn model(&self) -> TokenizerModel {
        self.model
    }

    /// Returns the total vocabulary size.
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// Returns the number of active GPT-2 merge rules loaded from `tokenizer.ggml.merges`.
    pub fn merge_count(&self) -> usize {
        self.merges.len()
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

    /// Returns whether this model's metadata requests appending EOS by default.
    pub const fn add_eos_token(&self) -> bool {
        self.add_eos_token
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
        self.encode_with_options(text, add_bos, false)
    }

    /// Encodes `text` into token IDs, optionally prepending `bos_token_id` when `add_bos`
    /// is true and appending `eos_token_id` when `add_eos` is true.
    pub fn encode_with_options(
        &self,
        text: &str,
        add_bos: bool,
        add_eos: bool,
    ) -> Result<Vec<usize>> {
        let mut out = Vec::new();
        if add_bos {
            if let Some(bos) = self.bos_token_id {
                out.push(bos);
            }
        }
        if !text.is_empty() {
            match self.model {
                TokenizerModel::SentencePiece => self.encode_sentencepiece(text, &mut out)?,
                TokenizerModel::Gpt2 => self.encode_gpt2_text(text, &mut out)?,
            }
        }
        if add_eos {
            if let Some(eos) = self.eos_token_id {
                out.push(eos);
            }
        }
        Ok(out)
    }

    /// Encodes an arbitrary byte slice into token IDs (useful for testing all 256 byte values
    /// in GPT-2 byte-level BPE or raw byte fallback in SentencePiece).
    pub fn encode_bytes(&self, bytes: &[u8], add_bos: bool) -> Result<Vec<usize>> {
        let mut out = Vec::new();
        if add_bos {
            if let Some(bos) = self.bos_token_id {
                out.push(bos);
            }
        }
        if bytes.is_empty() {
            return Ok(out);
        }

        match self.model {
            TokenizerModel::Gpt2 => self.encode_gpt2_chunk(bytes, &mut out)?,
            TokenizerModel::SentencePiece => {
                if let Ok(text) = std::str::from_utf8(bytes) {
                    self.encode_sentencepiece(text, &mut out)?;
                } else {
                    for &byte in bytes {
                        self.push_spm_byte_fallback(byte, &mut out)?;
                    }
                }
            }
        }
        Ok(out)
    }

    /// Decodes a sequence of token IDs into raw bytes.
    ///
    /// Skips control/unused tokens and reverses SentencePiece `▁`/`<0xNN>` or GPT-2
    /// byte-to-unicode mappings without performing lossy UTF-8 replacement.
    pub fn decode_to_bytes(&self, tokens: &[usize]) -> Result<Vec<u8>> {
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
            if matches!(tt, TokenType::Control | TokenType::Unused)
                || self.tokens[token_id].is_empty()
            {
                continue;
            }
            if !seen_non_control {
                seen_non_control = true;
                if self.model == TokenizerModel::SentencePiece
                    && self.add_space_prefix
                    && self.spm_byte_for_token(token_id).is_none()
                    && self.tokens[token_id].starts_with(SENTENCEPIECE_SPACE)
                {
                    strip_dummy_space = true;
                }
            }
            self.append_token_bytes(token_id, &mut raw_bytes)?;
        }

        if strip_dummy_space && raw_bytes.first() == Some(&b' ') {
            raw_bytes.remove(0);
        }
        Ok(raw_bytes)
    }

    /// Decodes a sequence of token IDs into a UTF-8 string.
    ///
    /// Skips control/unused tokens, reverses `▁`/`Ġ`/`Ċ` markers and `<0xNN>` byte fallbacks,
    /// strips a single leading SentencePiece dummy space when `add_space_prefix` is enabled,
    /// and replaces any invalid byte sequences with `U+FFFD`.
    pub fn decode(&self, tokens: &[usize]) -> Result<String> {
        let raw_bytes = self.decode_to_bytes(tokens)?;
        Ok(String::from_utf8_lossy(&raw_bytes).into_owned())
    }

    /// Creates a [`StreamingDecoder`] bound to this tokenizer for incremental UTF-8 streaming.
    pub fn streaming_decoder(&self) -> StreamingDecoder<'_> {
        StreamingDecoder::new(self)
    }

    fn spm_byte_for_token(&self, token_id: usize) -> Option<u8> {
        if self.model != TokenizerModel::SentencePiece {
            return None;
        }
        let piece = self.tokens.get(token_id)?;
        let byte = parse_spm_byte_token(piece)?;
        if self.token_types[token_id] == TokenType::Byte
            || self.spm_byte_tokens[byte as usize] == Some(token_id)
        {
            Some(byte)
        } else {
            None
        }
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
                if let Some(byte) = self.spm_byte_for_token(token_id) {
                    dst.push(byte);
                    return Ok(());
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
            TokenizerModel::Gpt2 => {
                append_gpt2_unicode_bytes(piece, dst);
            }
        }
        Ok(())
    }

    fn push_spm_byte_fallback(&self, byte: u8, out: &mut Vec<usize>) -> Result<()> {
        if let Some(byte_id) = self.spm_byte_tokens[byte as usize] {
            out.push(byte_id);
            Ok(())
        } else if let Some(unk_id) = self.unk_token_id {
            out.push(unk_id);
            Ok(())
        } else {
            Err(GgufError::Tokenizer(format!(
                "no vocabulary token or <0x{byte:02X}> byte fallback in tokenizer"
            )))
        }
    }

    fn encode_sentencepiece(&self, text: &str, out: &mut Vec<usize>) -> Result<()> {
        let mut escaped = String::with_capacity(text.len().saturating_add(3));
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

            let merged_next = right_sym.next;
            symbols[bigram.left].len += right_sym.len;
            symbols[bigram.left].next = merged_next;
            symbols[bigram.right].len = 0;
            if let Some(next_idx) = merged_next {
                symbols[next_idx].prev = Some(bigram.left);
            }

            if let Some(prev_idx) = symbols[bigram.left].prev {
                self.try_push_spm_bigram(&escaped, &symbols, prev_idx, bigram.left, &mut queue);
            }
            if let Some(next_idx) = merged_next {
                self.try_push_spm_bigram(&escaped, &symbols, bigram.left, next_idx, &mut queue);
            }
        }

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
                let bytes = slice.as_bytes();
                let has_any_byte_tok = bytes
                    .iter()
                    .any(|&b| self.spm_byte_tokens[b as usize].is_some());
                if !has_any_byte_tok {
                    if let Some(unk_id) = self.unk_token_id {
                        out.push(unk_id);
                        continue;
                    }
                }
                for &byte in bytes {
                    self.push_spm_byte_fallback(byte, out)?;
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

    fn encode_gpt2_text(&self, text: &str, out: &mut Vec<usize>) -> Result<()> {
        if self.gpt2_pre == Gpt2PreTokenizer::None {
            return self.encode_gpt2_chunk(text.as_bytes(), out);
        }
        for chunk in pretokenize_gpt2(text, self.gpt2_pre) {
            self.encode_gpt2_chunk(chunk.as_bytes(), out)?;
        }
        Ok(())
    }

    fn encode_gpt2_chunk(&self, chunk: &[u8], out: &mut Vec<usize>) -> Result<()> {
        if chunk.is_empty() {
            return Ok(());
        }

        let mut encoded = String::with_capacity(chunk.len().saturating_mul(2));
        let mut symbols: Vec<Symbol> = Vec::with_capacity(chunk.len());
        for &byte in chunk {
            let start = encoded.len();
            let ch = gpt2_byte_to_char(byte);
            encoded.push(ch);
            let idx = symbols.len();
            symbols.push(Symbol {
                start,
                len: ch.len_utf8(),
                prev: idx.checked_sub(1),
                next: None,
            });
            if idx > 0 {
                symbols[idx - 1].next = Some(idx);
            }
        }

        if !self.merges.is_empty() && symbols.len() > 1 {
            let mut queue: BinaryHeap<BpeBigram> = BinaryHeap::new();
            let mut pair_buf = String::new();
            for i in 0..symbols.len() - 1 {
                self.try_push_bpe_bigram(&encoded, &symbols, i, i + 1, &mut pair_buf, &mut queue);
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

                let merged_next = right_sym.next;
                symbols[bigram.left].len += right_sym.len;
                symbols[bigram.left].next = merged_next;
                symbols[bigram.right].len = 0;
                if let Some(next_idx) = merged_next {
                    symbols[next_idx].prev = Some(bigram.left);
                }

                if let Some(prev_idx) = symbols[bigram.left].prev {
                    self.try_push_bpe_bigram(
                        &encoded,
                        &symbols,
                        prev_idx,
                        bigram.left,
                        &mut pair_buf,
                        &mut queue,
                    );
                }
                if let Some(next_idx) = merged_next {
                    self.try_push_bpe_bigram(
                        &encoded,
                        &symbols,
                        bigram.left,
                        next_idx,
                        &mut pair_buf,
                        &mut queue,
                    );
                }
            }
        }

        let mut cursor = Some(0usize);
        while let Some(idx) = cursor {
            let sym = symbols[idx];
            cursor = sym.next;
            if sym.len == 0 {
                continue;
            }
            let slice = &encoded[sym.start..sym.start + sym.len];
            if let Some(&id) = self.bpe_token_to_id.get(slice) {
                out.push(id);
            } else if let Some(unk_id) = self.unk_token_id {
                out.push(unk_id);
            } else {
                return Err(GgufError::Tokenizer(format!(
                    "GPT-2 byte-level symbol {slice:?} not found in vocabulary"
                )));
            }
        }

        Ok(())
    }

    fn try_push_bpe_bigram(
        &self,
        encoded: &str,
        symbols: &[Symbol],
        left: usize,
        right: usize,
        pair_buf: &mut String,
        queue: &mut BinaryHeap<BpeBigram>,
    ) {
        let l = symbols[left];
        let r = symbols[right];
        if l.len == 0 || r.len == 0 {
            return;
        }
        let left_str = &encoded[l.start..l.start + l.len];
        let right_str = &encoded[r.start..r.start + r.len];
        pair_buf.clear();
        pair_buf.push_str(left_str);
        pair_buf.push(' ');
        pair_buf.push_str(right_str);
        if let Some(&rank) = self.merges.get(pair_buf.as_str()) {
            queue.push(BpeBigram {
                left,
                right,
                rank,
                size: l.len + r.len,
            });
        }
    }
}

/// Incremental UTF-8 token decoder that buffers incomplete multi-byte UTF-8 sequences
/// across consecutive tokens and emits valid UTF-8 strings as soon as codepoints complete.
#[derive(Debug, Clone)]
pub struct StreamingDecoder<'a> {
    tokenizer: &'a Tokenizer,
    pending: Vec<u8>,
    strip_leading_space: bool,
    seen_non_control: bool,
}

impl<'a> StreamingDecoder<'a> {
    /// Creates a new streaming UTF-8 decoder backed by `tokenizer`.
    ///
    /// Preserves leading SentencePiece `▁` spaces by default so mid-stream generation after a
    /// non-empty prompt keeps word-boundary spacing intact. Use
    /// [`Self::with_strip_leading_space`] when decoding from the start of a SentencePiece sequence.
    pub fn new(tokenizer: &'a Tokenizer) -> Self {
        Self::with_strip_leading_space(tokenizer, false)
    }

    /// Creates a new streaming UTF-8 decoder backed by `tokenizer`, optionally stripping a
    /// single leading SentencePiece dummy space (`▁`) on the first non-control token when
    /// `add_space_prefix` is enabled.
    pub fn with_strip_leading_space(tokenizer: &'a Tokenizer, strip_leading_space: bool) -> Self {
        Self {
            tokenizer,
            pending: Vec::with_capacity(64),
            strip_leading_space,
            seen_non_control: false,
        }
    }

    /// Enables or disables stripping a single leading SentencePiece dummy space (`▁`) on the
    /// first non-control token in the stream.
    pub fn set_strip_leading_space(&mut self, strip: bool) {
        self.strip_leading_space = strip;
    }

    /// Feeds one generated `token_id` and immediately returns any newly completed valid UTF-8 text.
    ///
    /// Incomplete trailing multi-byte UTF-8 prefixes (1–3 bytes) remain buffered until subsequent
    /// tokens supply the remaining continuation bytes or [`Self::flush`] is called on EOS.
    pub fn push(&mut self, token_id: usize) -> Result<String> {
        let mut emitted = String::new();
        self.push_into(token_id, &mut emitted)?;
        Ok(emitted)
    }

    /// Feeds one generated `token_id` and appends any newly completed valid UTF-8 text into `out`,
    /// avoiding per-token heap allocations when the caller reuses `out`.
    pub fn push_into(&mut self, token_id: usize, out: &mut String) -> Result<()> {
        let tt = self.tokenizer.token_type(token_id).ok_or_else(|| {
            GgufError::Tokenizer(format!(
                "token_id {token_id} out of bounds for vocab size {}",
                self.tokenizer.vocab_size()
            ))
        })?;
        if matches!(tt, TokenType::Control | TokenType::Unused)
            || self.tokenizer.tokens[token_id].is_empty()
        {
            return Ok(());
        }

        let mut pending_strip_space = false;
        if !self.seen_non_control {
            self.seen_non_control = true;
            if self.strip_leading_space
                && self.tokenizer.model == TokenizerModel::SentencePiece
                && self.tokenizer.add_space_prefix
                && self.tokenizer.spm_byte_for_token(token_id).is_none()
                && self.tokenizer.tokens[token_id].starts_with(SENTENCEPIECE_SPACE)
            {
                pending_strip_space = true;
            }
        }

        let start_len = self.pending.len();
        self.tokenizer
            .append_token_bytes(token_id, &mut self.pending)?;
        if pending_strip_space && self.pending.get(start_len) == Some(&b' ') {
            self.pending.remove(start_len);
        }
        self.drain_utf8_into(false, out);
        Ok(())
    }

    /// Flushes any remaining buffered bytes on end-of-stream (EOS), replacing incomplete UTF-8
    /// sequences with `U+FFFD` (`\u{FFFD}`) and clearing the internal buffer.
    pub fn flush(&mut self) -> String {
        let mut emitted = String::new();
        self.flush_into(&mut emitted);
        emitted
    }

    /// Flushes any remaining buffered bytes on end-of-stream (EOS) directly into `out`.
    pub fn flush_into(&mut self, out: &mut String) {
        self.drain_utf8_into(true, out);
    }

    /// Returns `true` if incomplete UTF-8 bytes are currently buffered waiting for more tokens.
    pub fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }

    /// Discards any buffered incomplete bytes without emitting output.
    pub fn reset(&mut self) {
        self.pending.clear();
        self.seen_non_control = false;
    }

    fn drain_utf8_into(&mut self, flush: bool, emitted: &mut String) {
        while !self.pending.is_empty() {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    emitted.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        if let Ok(prefix) = std::str::from_utf8(&self.pending[..valid_up_to]) {
                            emitted.push_str(prefix);
                        }
                        self.pending.drain(..valid_up_to);
                        continue;
                    }
                    match err.error_len() {
                        Some(bad_len) => {
                            emitted.push(char::REPLACEMENT_CHARACTER);
                            self.pending.drain(..bad_len);
                        }
                        None => {
                            if flush {
                                emitted.push(char::REPLACEMENT_CHARACTER);
                                self.pending.clear();
                            }
                            break;
                        }
                    }
                }
            }
        }
    }
}

/// Lossless pure-Rust pre-tokenizer matching GPT-2, SmolLM2, Qwen2, and Llama-3 regex splitting
/// rules when `tokenizer.ggml.pre` is set. Every byte of `text` belongs to exactly one slice.
fn pretokenize_gpt2(text: &str, mode: Gpt2PreTokenizer) -> Vec<&str> {
    let mut chunks = Vec::new();
    match mode {
        Gpt2PreTokenizer::None => {
            if !text.is_empty() {
                chunks.push(text);
            }
        }
        Gpt2PreTokenizer::Gpt2 => pretokenize_gpt2_style(text, &mut chunks),
        Gpt2PreTokenizer::SmolLm => pretokenize_smollm(text, &mut chunks),
        Gpt2PreTokenizer::Qwen2 => pretokenize_cl100k_style(text, 1, &mut chunks),
        Gpt2PreTokenizer::Llama3 => pretokenize_cl100k_style(text, 3, &mut chunks),
    }
    chunks
}

/// SmolLM / SmolLM2 pre-tokenizer: isolates every single `\p{N}` digit first, then applies
/// standard GPT-2 splitting rules to each non-digit span.
fn pretokenize_smollm<'a>(text: &'a str, chunks: &mut Vec<&'a str>) {
    let mut span_start = 0usize;
    for (idx, ch) in text.char_indices() {
        if is_unicode_number(ch) {
            if idx > span_start {
                pretokenize_gpt2_style(&text[span_start..idx], chunks);
            }
            let next = idx + ch.len_utf8();
            chunks.push(&text[idx..next]);
            span_start = next;
        }
    }
    if span_start < text.len() {
        pretokenize_gpt2_style(&text[span_start..], chunks);
    }
}

/// Standard GPT-2 pre-tokenizer:
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
fn pretokenize_gpt2_style<'a>(text: &'a str, chunks: &mut Vec<&'a str>) {
    let mut pos = 0usize;
    let len = text.len();

    while pos < len {
        let rest = &text[pos..];

        // 1. Case-sensitive English contractions: 's|'t|'re|'ve|'m|'ll|'d
        if let Some(clen) = match_contraction(rest, false) {
            chunks.push(&text[pos..pos + clen]);
            pos += clen;
            continue;
        }

        let mut chars = rest.char_indices();
        let Some((_, first)) = chars.next() else {
            break;
        };
        let first_end = first.len_utf8();

        // 2. Letters: " ?\p{L}+"
        if is_unicode_letter(first) {
            let end = take_while_end(rest, first_end, is_unicode_letter);
            chunks.push(&text[pos..pos + end]);
            pos += end;
            continue;
        }
        if first == ' ' {
            if let Some((_, second)) = chars.clone().next() {
                if is_unicode_letter(second) {
                    let end =
                        take_while_end(rest, first_end + second.len_utf8(), is_unicode_letter);
                    chunks.push(&text[pos..pos + end]);
                    pos += end;
                    continue;
                }
            }
        }

        // 3. Numbers: " ?\p{N}+"
        if is_unicode_number(first) {
            let end = take_while_end(rest, first_end, is_unicode_number);
            chunks.push(&text[pos..pos + end]);
            pos += end;
            continue;
        }
        if first == ' ' {
            if let Some((_, second)) = chars.clone().next() {
                if is_unicode_number(second) {
                    let end =
                        take_while_end(rest, first_end + second.len_utf8(), is_unicode_number);
                    chunks.push(&text[pos..pos + end]);
                    pos += end;
                    continue;
                }
            }
        }

        // 4. Punctuation/symbols: " ?[^\s\p{L}\p{N}]+"
        let punct_start = if first == ' ' {
            match chars.clone().next() {
                Some((_, next_ch)) if is_punct_or_symbol(next_ch) => Some(first_end),
                _ => None,
            }
        } else if is_punct_or_symbol(first) {
            Some(0)
        } else {
            None
        };
        if let Some(pstart) = punct_start {
            let end = take_while_end(rest, pstart, is_punct_or_symbol);
            chunks.push(&text[pos..pos + end]);
            pos += end;
            continue;
        }

        // 5. Whitespace: "\s+(?!\S)|\s+"
        let ws_end = take_while_end(rest, 0, char::is_whitespace);
        debug_assert!(ws_end > 0, "remaining character must be whitespace");
        let ws_slice = &rest[..ws_end];
        if ws_end < rest.len() {
            if let Some((last_ws_start, _)) = ws_slice.char_indices().last() {
                if last_ws_start > 0 {
                    chunks.push(&text[pos..pos + last_ws_start]);
                    pos += last_ws_start;
                    continue;
                }
            }
        }
        chunks.push(&text[pos..pos + ws_end]);
        pos += ws_end;
    }
}

/// Qwen2 (`max_digits = 1`) and Llama-3 (`max_digits = 3`) pre-tokenizer:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,M}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn pretokenize_cl100k_style<'a>(text: &'a str, max_digits: usize, chunks: &mut Vec<&'a str>) {
    let mut pos = 0usize;
    let len = text.len();

    while pos < len {
        let rest = &text[pos..];

        // 1. Case-insensitive English contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if let Some(clen) = match_contraction(rest, true) {
            chunks.push(&text[pos..pos + clen]);
            pos += clen;
            continue;
        }

        let mut chars = rest.char_indices();
        let Some((_, first)) = chars.next() else {
            break;
        };
        let first_end = first.len_utf8();

        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if is_unicode_letter(first) {
            let end = take_while_end(rest, first_end, is_unicode_letter);
            chunks.push(&text[pos..pos + end]);
            pos += end;
            continue;
        }
        if first != '\r' && first != '\n' && !is_unicode_number(first) {
            if let Some((_, second)) = chars.clone().next() {
                if is_unicode_letter(second) {
                    let end =
                        take_while_end(rest, first_end + second.len_utf8(), is_unicode_letter);
                    chunks.push(&text[pos..pos + end]);
                    pos += end;
                    continue;
                }
            }
        }

        // 3. Numbers: \p{N} (Qwen2) or \p{N}{1,3} (Llama3)
        if is_unicode_number(first) {
            let mut end = first_end;
            for (count, (idx, ch)) in (1usize..).zip(rest[first_end..].char_indices()) {
                if count >= max_digits || !is_unicode_number(ch) {
                    break;
                }
                end = first_end + idx + ch.len_utf8();
            }
            chunks.push(&text[pos..pos + end]);
            pos += end;
            continue;
        }

        // 4. Punctuation: " ?[^\s\p{L}\p{N}]+[\r\n]*"
        let punct_start = if first == ' ' {
            match chars.clone().next() {
                Some((_, next_ch)) if is_punct_or_symbol(next_ch) => Some(first_end),
                _ => None,
            }
        } else if is_punct_or_symbol(first) {
            Some(0)
        } else {
            None
        };
        if let Some(pstart) = punct_start {
            let mut end = take_while_end(rest, pstart, is_punct_or_symbol);
            end = take_while_end(rest, end, |c| c == '\r' || c == '\n');
            chunks.push(&text[pos..pos + end]);
            pos += end;
            continue;
        }

        // 5. Whitespace + newlines: \s*[\r\n]+  or  \s+(?!\S)  or  \s+
        let ws_end = take_while_end(rest, 0, char::is_whitespace);
        debug_assert!(ws_end > 0, "remaining character must be whitespace");
        let ws_slice = &rest[..ws_end];
        if let Some(last_nl_idx) = ws_slice.rfind(['\r', '\n']) {
            let nl_end = last_nl_idx + 1;
            chunks.push(&text[pos..pos + nl_end]);
            pos += nl_end;
            continue;
        }
        // If whitespace is followed by non-whitespace and has >= 2 whitespace chars,
        // leave the final whitespace char so it can attach to the next word/punctuation.
        if ws_end < rest.len() {
            if let Some((last_ws_start, _)) = ws_slice.char_indices().last() {
                if last_ws_start > 0 {
                    chunks.push(&text[pos..pos + last_ws_start]);
                    pos += last_ws_start;
                    continue;
                }
            }
        }
        chunks.push(&text[pos..pos + ws_end]);
        pos += ws_end;
    }
}

#[inline]
fn is_unicode_number(ch: char) -> bool {
    ch.is_numeric()
}

/// Strictly disjoint from [`is_unicode_number`] so Unicode `Nl` (e.g. Roman numeral `Ⅰ`)
/// classifies under `\p{N}` rather than `\p{L}`, matching PCRE2/tiktoken semantics.
#[inline]
fn is_unicode_letter(ch: char) -> bool {
    ch.is_alphabetic() && !ch.is_numeric()
}

#[inline]
fn is_punct_or_symbol(ch: char) -> bool {
    !ch.is_whitespace() && !is_unicode_letter(ch) && !is_unicode_number(ch)
}

fn take_while_end(s: &str, start: usize, pred: fn(char) -> bool) -> usize {
    let mut end = start;
    for (idx, ch) in s[start..].char_indices() {
        if !pred(ch) {
            break;
        }
        end = start + idx + ch.len_utf8();
    }
    end
}

fn match_contraction(s: &str, case_insensitive: bool) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'\'') || bytes.len() < 2 {
        return None;
    }
    let b1 = if case_insensitive {
        bytes[1].to_ascii_lowercase()
    } else {
        bytes[1]
    };
    if matches!(b1, b's' | b't' | b'm' | b'd') {
        return Some(2);
    }
    if bytes.len() >= 3 {
        let b2 = if case_insensitive {
            bytes[2].to_ascii_lowercase()
        } else {
            bytes[2]
        };
        if matches!((b1, b2), (b'r', b'e') | (b'v', b'e') | (b'l', b'l')) {
            return Some(3);
        }
    }
    None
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

#[inline]
fn canonical_score(score: f32) -> f32 {
    // Normalize `-0.0` to `+0.0` so signed zeros tie numerically and break left-to-right.
    if score == 0.0 {
        0.0
    } else {
        score
    }
}

impl Ord for SpmBigram {
    fn cmp(&self, other: &Self) -> Ordering {
        canonical_score(self.score)
            .total_cmp(&canonical_score(other.score))
            .then_with(|| other.left.cmp(&self.left))
            .then_with(|| other.right.cmp(&self.right))
            .then_with(|| self.size.cmp(&other.size))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BpeBigram {
    left: usize,
    right: usize,
    rank: usize,
    size: usize,
}

impl PartialOrd for BpeBigram {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for BpeBigram {
    fn cmp(&self, other: &Self) -> Ordering {
        // Lower merge rank has higher priority; break ties left-to-right.
        other
            .rank
            .cmp(&self.rank)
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
    let id = match val {
        GgufValue::Uint8(v) => usize::from(*v),
        GgufValue::Uint16(v) => usize::from(*v),
        GgufValue::Uint32(v) => usize::try_from(*v)
            .map_err(|_| GgufError::Tokenizer(format!("{key} ({v}) overflows usize")))?,
        GgufValue::Uint64(v) => usize::try_from(*v)
            .map_err(|_| GgufError::Tokenizer(format!("{key} ({v}) overflows usize")))?,
        GgufValue::Int8(v) => usize::try_from(*v)
            .map_err(|_| GgufError::Tokenizer(format!("{key} ({v}) must be non-negative")))?,
        GgufValue::Int16(v) => usize::try_from(*v)
            .map_err(|_| GgufError::Tokenizer(format!("{key} ({v}) must be non-negative")))?,
        GgufValue::Int32(v) => usize::try_from(*v)
            .map_err(|_| GgufError::Tokenizer(format!("{key} ({v}) must be non-negative")))?,
        GgufValue::Int64(v) => usize::try_from(*v)
            .map_err(|_| GgufError::Tokenizer(format!("{key} ({v}) must be non-negative")))?,
        other => {
            return Err(GgufError::InvalidMetadataType {
                key: key.to_string(),
                expected: "integer",
                actual: other.value_type().to_string(),
            });
        }
    };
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
            GgufValue::Uint8(v) => buf.push(*v),
            GgufValue::Int8(v) => buf.push(*v as u8),
            GgufValue::Uint16(v) => buf.extend_from_slice(&v.to_le_bytes()),
            GgufValue::Int16(v) => buf.extend_from_slice(&v.to_le_bytes()),
            GgufValue::Uint32(v) => buf.extend_from_slice(&v.to_le_bytes()),
            GgufValue::Int32(v) => buf.extend_from_slice(&v.to_le_bytes()),
            GgufValue::Uint64(v) => buf.extend_from_slice(&v.to_le_bytes()),
            GgufValue::Int64(v) => buf.extend_from_slice(&v.to_le_bytes()),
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

        for (tok, tt) in [("<unk>", 2), ("<s>", 3), ("</s>", 3)] {
            tokens.push(GgufValue::String(tok.to_string()));
            scores.push(GgufValue::Float32(0.0));
            types.push(GgufValue::Int32(tt));
        }
        for b in 0u8..=255 {
            tokens.push(GgufValue::String(format!("<0x{b:02X}>")));
            scores.push(GgufValue::Float32(0.0));
            types.push(GgufValue::Int32(6));
        }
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

    fn build_gpt2_tokenizer(
        extra_tokens: &[&str],
        merges: &[&str],
        pre: Option<&str>,
    ) -> Tokenizer {
        let mut tokens = Vec::new();
        let mut types = Vec::new();

        // 0..256: all 256 byte-to-unicode single-byte tokens
        for b in 0u8..=255 {
            tokens.push(GgufValue::String(gpt2_byte_to_char(b).to_string()));
            types.push(GgufValue::Int32(1));
        }
        for &tok in extra_tokens {
            tokens.push(GgufValue::String(tok.to_string()));
            types.push(GgufValue::Int32(1));
        }
        let bos_id = tokens.len() as u32;
        tokens.push(GgufValue::String("<|im_start|>".to_string()));
        types.push(GgufValue::Int32(3));
        let eos_id = tokens.len() as u32;
        tokens.push(GgufValue::String("<|endoftext|>".to_string()));
        types.push(GgufValue::Int32(3));

        let merge_vals: Vec<GgufValue> = merges
            .iter()
            .map(|m| GgufValue::String((*m).to_string()))
            .collect();

        let mut kvs = vec![
            ("tokenizer.ggml.model", GgufValue::String("gpt2".into())),
            ("tokenizer.ggml.tokens", GgufValue::Array(tokens)),
            ("tokenizer.ggml.token_type", GgufValue::Array(types)),
            ("tokenizer.ggml.merges", GgufValue::Array(merge_vals)),
            ("tokenizer.ggml.bos_token_id", GgufValue::Uint32(bos_id)),
            ("tokenizer.ggml.eos_token_id", GgufValue::Uint32(eos_id)),
            ("tokenizer.ggml.add_bos_token", GgufValue::Bool(false)),
        ];
        if let Some(p) = pre {
            kvs.push(("tokenizer.ggml.pre", GgufValue::String(p.to_string())));
        }
        let gguf = build_gguf_with_kvs(kvs);
        Tokenizer::from_gguf(&gguf).expect("gpt2 tokenizer should load")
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
                ("ab", -1.0),
                ("bc", -0.2),
            ],
            true,
        );

        let ids = tok.encode("hello world!", true).unwrap();
        let pieces: Vec<&str> = ids.iter().map(|&id| tok.token_piece(id).unwrap()).collect();
        assert_eq!(pieces, vec!["<s>", "▁hello", "▁world", "!"]);
        assert_eq!(tok.decode(&ids).unwrap(), "hello world!");

        let abc_ids = tok.encode("abc", false).unwrap();
        let abc_pieces: Vec<&str> = abc_ids
            .iter()
            .map(|&id| tok.token_piece(id).unwrap())
            .collect();
        assert_eq!(abc_pieces, vec!["▁", "a", "bc"]);
        assert_eq!(tok.decode(&abc_ids).unwrap(), "abc");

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

        let literal_ids = tok.encode("<0x41>", false).unwrap();
        assert_eq!(tok.decode(&literal_ids).unwrap(), "<0x41>");
    }

    #[test]
    fn sentencepiece_handles_empty_ties_and_malformed_metadata() {
        let tok = build_spm_tokenizer(&[("aa", -0.5)], false);
        assert_eq!(tok.encode("", false).unwrap(), Vec::<usize>::new());
        assert_eq!(tok.encode("", true).unwrap(), vec![1]);
        assert_eq!(tok.decode(&[1, 2]).unwrap(), "");

        let aaa = tok.encode("aaa", false).unwrap();
        let aaa_pieces: Vec<&str> = aaa.iter().map(|&id| tok.token_piece(id).unwrap()).collect();
        assert_eq!(aaa_pieces, vec!["aa", "a"]);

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

    #[test]
    fn gpt2_byte_unicode_table_is_bijective_and_matches_standard_markers() {
        assert_eq!(gpt2_byte_to_char(0x20), 'Ġ');
        assert_eq!(gpt2_byte_to_char(0x0A), 'Ċ');
        assert_eq!(gpt2_byte_to_char(0x09), 'ĉ');
        assert_eq!(gpt2_byte_to_char(0x00), 'Ā');
        assert_eq!(gpt2_byte_to_char(b'!'), '!');
        assert_eq!(gpt2_byte_to_char(b'~'), '~');
        assert_eq!(gpt2_byte_to_char(0xAD), 'Ń');

        let mut seen = std::collections::HashSet::new();
        for b in 0u8..=255 {
            let ch = gpt2_byte_to_char(b);
            assert!(
                seen.insert(ch),
                "duplicate unicode char {ch:?} for byte {b}"
            );
            assert_eq!(gpt2_char_to_byte(ch), Some(b));
        }
        assert_eq!(seen.len(), 256);

        let all_bytes: Vec<u8> = (0u8..=255).collect();
        let encoded = gpt2_bytes_to_unicode(&all_bytes);
        assert_eq!(gpt2_unicode_to_bytes(&encoded), all_bytes);
    }

    #[test]
    fn gpt2_bpe_merges_lowest_rank_first_handles_stale_right_growth_and_streaming_utf8() {
        // Rank 0 ("b c") beats Rank 1 ("a b"); no ("a bc") merge -> stale ("a","b") must NOT fire!
        let tok = build_gpt2_tokenizer(
            &[
                "bc", "ab", "he", "hel", "hell", "hello", "Ġw", "Ġwo", "Ġwor", "Ġworl", "Ġworld",
            ],
            &[
                "b c", "a b", "h e", "he l", "hel l", "hell o", "Ġ w", "Ġw o", "Ġwo r", "Ġwor l",
                "Ġworl d",
            ],
            Some("qwen2"),
        );

        let abc = tok.encode("abc", false).unwrap();
        let abc_pieces: Vec<&str> = abc.iter().map(|&id| tok.token_piece(id).unwrap()).collect();
        assert_eq!(abc_pieces, vec!["a", "bc"]);
        assert_eq!(tok.decode(&abc).unwrap(), "abc");

        let hw = tok.encode("hello world\n", false).unwrap();
        let hw_pieces: Vec<&str> = hw.iter().map(|&id| tok.token_piece(id).unwrap()).collect();
        assert_eq!(hw_pieces, vec!["hello", "Ġworld", "Ċ"]);
        assert_eq!(tok.decode(&hw).unwrap(), "hello world\n");

        // All 256 byte values round-trip through full BPE encode_bytes -> decode_to_bytes.
        let all_bytes: Vec<u8> = (0u8..=255).collect();
        let byte_ids = tok.encode_bytes(&all_bytes, false).unwrap();
        assert_eq!(tok.decode_to_bytes(&byte_ids).unwrap(), all_bytes);

        // Stream 4-byte emoji 🦀 (F0 9F A6 80) across 4 single-byte tokens.
        let crab_ids = tok.encode("🦀", false).unwrap();
        assert_eq!(crab_ids.len(), 4);
        let mut decoder = tok.streaming_decoder();
        assert_eq!(decoder.push(crab_ids[0]).unwrap(), "");
        assert!(decoder.has_pending());
        assert_eq!(decoder.push(crab_ids[1]).unwrap(), "");
        assert_eq!(decoder.push(crab_ids[2]).unwrap(), "");
        assert_eq!(decoder.push(crab_ids[3]).unwrap(), "🦀");
        assert!(!decoder.has_pending());
        assert_eq!(decoder.flush(), "");

        // Truncated UTF-8 at EOS flushes to replacement char.
        assert_eq!(decoder.push(crab_ids[0]).unwrap(), "");
        assert_eq!(decoder.push(crab_ids[1]).unwrap(), "");
        assert_eq!(decoder.flush(), "\u{FFFD}");
        assert!(!decoder.has_pending());

        // Pre-tokenizer is 100% lossless on mixed text, contractions, digits, newlines, emoji.
        let sample = "Don't stop!  12345\r\n  hello\t\tworld 🚀 're 'M";
        let chunks = pretokenize_gpt2(sample, Gpt2PreTokenizer::Qwen2);
        assert_eq!(chunks.concat(), sample);
    }

    #[test]
    fn pretokenizer_matches_exact_gpt2_smollm_qwen2_and_llama3_rules() {
        // GPT-2 (`gpt-2` / `default`): case-sensitive contractions, space-only prefix,
        // grouped digits with optional space, no newline attachment to punctuation or \s*[\r\n]+.
        assert_eq!(
            pretokenize_gpt2("(hello)", Gpt2PreTokenizer::Gpt2),
            vec!["(", "hello", ")"]
        );
        assert_eq!(
            pretokenize_gpt2(" 123", Gpt2PreTokenizer::Gpt2),
            vec![" 123"]
        );
        assert_eq!(
            pretokenize_gpt2("  123", Gpt2PreTokenizer::Gpt2),
            vec![" ", " 123"]
        );
        assert_eq!(
            pretokenize_gpt2("!\n", Gpt2PreTokenizer::Gpt2),
            vec!["!", "\n"]
        );
        assert_eq!(
            pretokenize_gpt2(" !\n\n", Gpt2PreTokenizer::Gpt2),
            vec![" !", "\n\n"]
        );
        assert_eq!(
            pretokenize_gpt2("A'S", Gpt2PreTokenizer::Gpt2),
            vec!["A", "'", "S"]
        );
        assert_eq!(
            pretokenize_gpt2("a'b", Gpt2PreTokenizer::Gpt2),
            vec!["a", "'", "b"]
        );
        assert_eq!(
            pretokenize_gpt2(" \n  hello", Gpt2PreTokenizer::Gpt2),
            vec![" \n ", " hello"]
        );
        assert_eq!(
            pretokenize_gpt2("   \n\n  ", Gpt2PreTokenizer::Gpt2),
            vec!["   \n\n  "]
        );
        assert_eq!(
            pretokenize_gpt2("\thello", Gpt2PreTokenizer::Gpt2),
            vec!["\t", "hello"]
        );
        assert_eq!(
            pretokenize_gpt2(" \r\nhello", Gpt2PreTokenizer::Gpt2),
            vec![" \r", "\n", "hello"]
        );

        // SmolLM2 (`smollm` / `smollm2`): individual digits + GPT-2 rules (NOT Qwen2 rules).
        assert_eq!(
            pretokenize_gpt2("(hello)", Gpt2PreTokenizer::SmolLm),
            vec!["(", "hello", ")"]
        );
        assert_eq!(
            pretokenize_gpt2("!\n", Gpt2PreTokenizer::SmolLm),
            vec!["!", "\n"]
        );
        assert_eq!(
            pretokenize_gpt2("A'S", Gpt2PreTokenizer::SmolLm),
            vec!["A", "'", "S"]
        );
        assert_eq!(
            pretokenize_gpt2(" 123", Gpt2PreTokenizer::SmolLm),
            vec![" ", "1", "2", "3"]
        );
        assert_eq!(
            pretokenize_gpt2("  12", Gpt2PreTokenizer::SmolLm),
            vec!["  ", "1", "2"]
        );
        assert_eq!(
            pretokenize_gpt2("Don't stop! 42", Gpt2PreTokenizer::SmolLm),
            vec!["Don", "'t", " stop", "!", " ", "4", "2"]
        );

        // Qwen2 (`qwen2`): case-insensitive contractions, [^\r\n\p{L}\p{N}]?\p{L}+, single digit,
        // punctuation swallows [\r\n]*, and \s*[\r\n]+ splits after newlines.
        assert_eq!(
            pretokenize_gpt2("(hello)", Gpt2PreTokenizer::Qwen2),
            vec!["(hello", ")"]
        );
        assert_eq!(
            pretokenize_gpt2(" 123", Gpt2PreTokenizer::Qwen2),
            vec![" ", "1", "2", "3"]
        );
        assert_eq!(
            pretokenize_gpt2("!\n", Gpt2PreTokenizer::Qwen2),
            vec!["!\n"]
        );
        assert_eq!(
            pretokenize_gpt2("A'S", Gpt2PreTokenizer::Qwen2),
            vec!["A", "'S"]
        );
        assert_eq!(
            pretokenize_gpt2(" \n  hello", Gpt2PreTokenizer::Qwen2),
            vec![" \n", " ", " hello"]
        );
        assert_eq!(
            pretokenize_gpt2("   \n\n  ", Gpt2PreTokenizer::Qwen2),
            vec!["   \n\n", "  "]
        );
        assert_eq!(
            pretokenize_gpt2("\thello", Gpt2PreTokenizer::Qwen2),
            vec!["\thello"]
        );
        assert_eq!(
            pretokenize_gpt2("\t!hello", Gpt2PreTokenizer::Qwen2),
            vec!["\t", "!hello"]
        );

        // Llama-3 (`llama-bpe` / `llama3`): groups up to 3 digits.
        assert_eq!(
            pretokenize_gpt2("12345", Gpt2PreTokenizer::Llama3),
            vec!["123", "45"]
        );

        // Unicode Nl (Roman numeral 'Ⅰ', U+2160) is \p{N}, disjoint from \p{L}.
        assert_eq!(
            pretokenize_gpt2(" Ⅰ", Gpt2PreTokenizer::Qwen2),
            vec![" ", "Ⅰ"]
        );
        assert_eq!(
            pretokenize_gpt2(" Ⅰ", Gpt2PreTokenizer::SmolLm),
            vec![" ", "Ⅰ"]
        );
        assert_eq!(pretokenize_gpt2(" Ⅰ", Gpt2PreTokenizer::Gpt2), vec![" Ⅰ"]);
    }

    #[test]
    fn sentencepiece_hardening_fallback_types_signed_zero_single_unk_and_empty_tokens() {
        // 1. `<0xNN>` byte tokens marked Normal (1) instead of Byte (6) must still round-trip
        // emojis as raw UTF-8 bytes and must NOT hijack literal `"<0x41>"`.
        let mut tokens = vec![
            GgufValue::String("<unk>".into()),
            GgufValue::String("<s>".into()),
            GgufValue::String("</s>".into()),
            GgufValue::String("".into()), // empty normal token at id 3
        ];
        let mut scores = vec![
            GgufValue::Float32(0.0),
            GgufValue::Float32(0.0),
            GgufValue::Float32(0.0),
            GgufValue::Float32(-5.0),
        ];
        let mut types = vec![
            GgufValue::Int16(2),
            GgufValue::Int16(3),
            GgufValue::Int16(3),
            GgufValue::Int16(1),
        ];
        for b in 0u8..=255 {
            tokens.push(GgufValue::String(format!("<0x{b:02X}>")));
            scores.push(GgufValue::Float32(0.0));
            types.push(GgufValue::Int16(1)); // intentionally Normal instead of Byte!
        }
        for (piece, score) in [
            ("▁", -10.0),
            ("▁h", -2.0),
            ("▁hi", -1.0),
            ("a", -10.0),
            ("b", -10.0),
            ("c", -10.0),
            ("<", -10.0),
            ("0", -10.0),
            ("x", -10.0),
            ("4", -10.0),
            ("1", -10.0),
            (">", -10.0),
            ("ab", -0.0_f32), // signed negative zero
            ("bc", 0.0_f32),  // positive zero -> must tie with -0.0 and lose to leftmost "ab"!
        ] {
            tokens.push(GgufValue::String(piece.into()));
            scores.push(GgufValue::Float32(score));
            types.push(GgufValue::Int16(1));
        }

        let gguf = build_gguf_with_kvs(vec![
            ("tokenizer.ggml.model", GgufValue::String("llama".into())),
            ("tokenizer.ggml.tokens", GgufValue::Array(tokens)),
            ("tokenizer.ggml.scores", GgufValue::Array(scores)),
            ("tokenizer.ggml.token_type", GgufValue::Array(types)),
            ("tokenizer.ggml.unknown_token_id", GgufValue::Int32(0)),
            ("tokenizer.ggml.bos_token_id", GgufValue::Int32(1)),
            ("tokenizer.ggml.eos_token_id", GgufValue::Int32(2)),
        ]);
        let tok = Tokenizer::from_gguf(&gguf).expect("signed Int32 IDs and Int16 types must load");

        let rocket_ids = tok.encode("🚀", false).unwrap();
        assert_eq!(tok.decode(&rocket_ids).unwrap(), "🚀");

        let lit_ids = tok.encode("<0x41>", false).unwrap();
        assert_eq!(tok.decode(&lit_ids).unwrap(), "<0x41>");

        // Signed -0.0 vs +0.0 tie breaks left-to-right ("ab" before "bc").
        let abc = tok.encode("abc", false).unwrap();
        let abc_pieces: Vec<&str> = abc.iter().map(|&id| tok.token_piece(id).unwrap()).collect();
        assert_eq!(abc_pieces, vec!["▁", "ab", "c"]);

        // Empty normal token (id 3) between BOS and "▁hi" must not break dummy-space stripping.
        let hi_id = (0..tok.vocab_size())
            .find(|&id| tok.token_piece(id) == Some("▁hi"))
            .unwrap();
        assert_eq!(tok.decode(&[1, 3, hi_id]).unwrap(), "hi");

        // 2. Unknown 4-byte emoji with NO `<0xNN>` tokens and `unk_token_id = Some(0)` emits ONE `<unk>`.
        let no_bytes_gguf = build_gguf_with_kvs(vec![
            ("tokenizer.ggml.model", GgufValue::String("llama".into())),
            (
                "tokenizer.ggml.tokens",
                GgufValue::Array(vec![
                    GgufValue::String("<unk>".into()),
                    GgufValue::String("▁".into()),
                    GgufValue::String("a".into()),
                ]),
            ),
            (
                "tokenizer.ggml.token_type",
                GgufValue::Array(vec![
                    GgufValue::Int32(2),
                    GgufValue::Int32(1),
                    GgufValue::Int32(1),
                ]),
            ),
            ("tokenizer.ggml.unknown_token_id", GgufValue::Uint32(0)),
            ("tokenizer.ggml.add_space_prefix", GgufValue::Bool(false)),
        ]);
        let no_bytes_tok = Tokenizer::from_gguf(&no_bytes_gguf).unwrap();
        assert_eq!(no_bytes_tok.encode("🚀", false).unwrap(), vec![0]);

        // 3. Negative token IDs must be rejected cleanly.
        let neg_bos = build_gguf_with_kvs(vec![
            ("tokenizer.ggml.model", GgufValue::String("llama".into())),
            (
                "tokenizer.ggml.tokens",
                GgufValue::Array(vec![GgufValue::String("a".into())]),
            ),
            ("tokenizer.ggml.bos_token_id", GgufValue::Int32(-1)),
        ]);
        assert!(matches!(
            Tokenizer::from_gguf(&neg_bos),
            Err(GgufError::Tokenizer(_))
        ));
    }

    #[test]
    fn gpt2_rejects_multi_space_merge_handles_large_input_and_reuses_streaming_buffer() {
        // Malformed merge with >1 space ("a b c") must be rejected even if "ab c" is in vocab.
        let multi_space = build_gguf_with_kvs(vec![
            ("tokenizer.ggml.model", GgufValue::String("gpt2".into())),
            (
                "tokenizer.ggml.tokens",
                GgufValue::Array(vec![
                    GgufValue::String("a".into()),
                    GgufValue::String("b".into()),
                    GgufValue::String("c".into()),
                    GgufValue::String("a b".into()),
                    GgufValue::String("ab c".into()),
                ]),
            ),
            (
                "tokenizer.ggml.merges",
                GgufValue::Array(vec![GgufValue::String("a b c".into())]),
            ),
        ]);
        assert!(matches!(
            Tokenizer::from_gguf(&multi_space),
            Err(GgufError::Tokenizer(_))
        ));

        // Large repeated-character input scales cleanly in O(N log N) without blowup.
        let tok = build_gpt2_tokenizer(&["aa", "aaaa"], &["a a", "aa aa"], None);
        let big = "a".repeat(20_000);
        let big_ids = tok.encode(&big, false).unwrap();
        assert_eq!(big_ids.len(), 5_000);
        assert_eq!(tok.decode(&big_ids).unwrap(), big);

        // StreamingDecoder::push_into / flush_into matches String::from_utf8_lossy across
        // overlong, surrogate, and out-of-range invalid UTF-8 sequences without reallocating.
        let mut dec = tok.streaming_decoder();
        let mut buf = String::with_capacity(64);
        let initial_cap = buf.capacity();
        for seq in [
            vec![0xC0usize, 0xAF],           // overlong '/'
            vec![0xED, 0xA0, 0x80],          // UTF-16 surrogate U+D800
            vec![0xF4, 0x90, 0x80, 0x80],    // > U+10FFFF
            vec![0xF0, 0x9F, b'a' as usize], // truncated emoji followed by valid ASCII
        ] {
            let mut got = String::new();
            for &id in &seq {
                buf.clear();
                dec.push_into(id, &mut buf).unwrap();
                got.push_str(&buf);
            }
            buf.clear();
            dec.flush_into(&mut buf);
            got.push_str(&buf);

            let raw: Vec<u8> = seq.iter().map(|&b| b as u8).collect();
            assert_eq!(got, String::from_utf8_lossy(&raw));
        }
        assert_eq!(buf.capacity(), initial_cap);
    }

    #[test]
    fn streaming_decoder_strip_leading_space_and_reset_semantics() {
        let tok = build_spm_tokenizer(
            &[
                ("▁h", -2.0),
                ("▁he", -1.5),
                ("▁hel", -1.2),
                ("▁hell", -1.1),
                ("▁hello", -0.5),
                ("▁w", -2.0),
                ("▁wo", -1.5),
                ("▁wor", -1.2),
                ("▁worl", -1.1),
                ("▁world", -0.5),
            ],
            true,
        );
        let ids = tok.encode("hello world", true).unwrap();
        assert_eq!(tok.decode(&ids).unwrap(), "hello world");

        // Default StreamingDecoder preserves leading ' ' for mid-stream continuation.
        let mut default_dec = tok.streaming_decoder();
        let mut default_out = String::new();
        for &id in &ids {
            default_out.push_str(&default_dec.push(id).unwrap());
        }
        default_out.push_str(&default_dec.flush());
        assert_eq!(default_out, " hello world");

        // Opt-in strip_leading_space matches decode() across control/empty tokens and reset().
        let mut strip_dec = StreamingDecoder::with_strip_leading_space(&tok, true);
        let mut strip_out = String::new();
        for &id in &ids {
            strip_out.push_str(&strip_dec.push(id).unwrap());
        }
        strip_out.push_str(&strip_dec.flush());
        assert_eq!(strip_out, "hello world");

        // After reset(), strip_leading_space applies again to the next stream's first non-control token.
        strip_dec.reset();
        let mut second_out = String::new();
        for &id in &ids {
            second_out.push_str(&strip_dec.push(id).unwrap());
        }
        second_out.push_str(&strip_dec.flush());
        assert_eq!(second_out, "hello world");

        // Standalone `"▁"` token followed by `"▁world"` strips only the first dummy space.
        let sp_id = (0..tok.vocab_size())
            .find(|&id| tok.token_piece(id) == Some("▁"))
            .unwrap();
        let world_id = (0..tok.vocab_size())
            .find(|&id| tok.token_piece(id) == Some("▁world"))
            .unwrap();
        strip_dec.reset();
        assert_eq!(strip_dec.push(1).unwrap(), "");
        assert_eq!(strip_dec.push(sp_id).unwrap(), "");
        assert_eq!(strip_dec.push(world_id).unwrap(), " world");
        assert_eq!(strip_dec.flush(), "");

        // Explicit `<0x20>` byte token must NEVER be stripped even with strip_leading_space = true.
        let byte_space_id = 3 + 0x20usize;
        let a_id = (0..tok.vocab_size())
            .find(|&id| tok.token_piece(id) == Some("a"))
            .unwrap();
        strip_dec.reset();
        assert_eq!(strip_dec.push(byte_space_id).unwrap(), " ");
        assert_eq!(strip_dec.push(a_id).unwrap(), "a");

        // set_strip_leading_space toggles behavior dynamically.
        let mut dyn_dec = StreamingDecoder::new(&tok);
        dyn_dec.set_strip_leading_space(true);
        assert_eq!(dyn_dec.push(ids[0]).unwrap(), "");
        assert_eq!(dyn_dec.push(ids[1]).unwrap(), "hello");
        assert_eq!(dyn_dec.push(ids[2]).unwrap(), " world");

        // Out-of-bounds token ID does not mark seen_non_control.
        dyn_dec.reset();
        assert!(matches!(
            dyn_dec.push(tok.vocab_size() + 1),
            Err(GgufError::Tokenizer(_))
        ));
        assert_eq!(dyn_dec.push(ids[1]).unwrap(), "hello");

        // When add_space_prefix is false, strip_leading_space must NOT strip `"▁hello"`.
        let no_prefix_tok = build_spm_tokenizer(&[("▁hello", -0.5)], false);
        let hello_id = (0..no_prefix_tok.vocab_size())
            .find(|&id| no_prefix_tok.token_piece(id) == Some("▁hello"))
            .unwrap();
        let mut no_prefix_dec = StreamingDecoder::with_strip_leading_space(&no_prefix_tok, true);
        assert_eq!(no_prefix_dec.push(hello_id).unwrap(), " hello");
    }

    #[test]
    fn add_eos_token_metadata_encode_with_options_and_gpt2_pre_alias() {
        // Default add_eos_token is false when omitted.
        let spm_default = build_spm_tokenizer(&[("▁hi", -0.5)], true);
        assert!(!spm_default.add_eos_token());
        assert_eq!(
            spm_default.encode_with_options("hi", true, false).unwrap(),
            spm_default.encode("hi", true).unwrap()
        );
        let hi_bos_eos = spm_default.encode_with_options("hi", true, true).unwrap();
        assert_eq!(hi_bos_eos.first().copied(), spm_default.bos_token_id());
        assert_eq!(hi_bos_eos.last().copied(), spm_default.eos_token_id());
        assert_eq!(
            spm_default.encode_with_options("", false, true).unwrap(),
            vec![2]
        );
        assert_eq!(
            spm_default.encode_with_options("", true, true).unwrap(),
            vec![1, 2]
        );

        // Explicit `tokenizer.ggml.add_eos_token = true` is parsed and exposed, non-bool rejected.
        let with_eos_gguf = build_gguf_with_kvs(vec![
            ("tokenizer.ggml.model", GgufValue::String("gpt2".into())),
            (
                "tokenizer.ggml.tokens",
                GgufValue::Array(vec![
                    GgufValue::String("a".into()),
                    GgufValue::String("<|bos|>".into()),
                    GgufValue::String("<|eos|>".into()),
                ]),
            ),
            (
                "tokenizer.ggml.token_type",
                GgufValue::Array(vec![
                    GgufValue::Int32(1),
                    GgufValue::Int32(3),
                    GgufValue::Int32(3),
                ]),
            ),
            ("tokenizer.ggml.bos_token_id", GgufValue::Uint32(1)),
            ("tokenizer.ggml.eos_token_id", GgufValue::Uint32(2)),
            ("tokenizer.ggml.add_eos_token", GgufValue::Bool(true)),
            ("tokenizer.ggml.pre", GgufValue::String("gpt2".into())),
        ]);
        let gpt2_eos = Tokenizer::from_gguf(&with_eos_gguf).unwrap();
        assert!(gpt2_eos.add_eos_token());
        assert_eq!(
            gpt2_eos.encode_with_options("a", true, true).unwrap(),
            vec![1, 0, 2]
        );
        assert_eq!(
            gpt2_eos.encode_with_options("a", false, true).unwrap(),
            vec![0, 2]
        );

        let bad_eos_flag = build_gguf_with_kvs(vec![
            ("tokenizer.ggml.model", GgufValue::String("llama".into())),
            (
                "tokenizer.ggml.tokens",
                GgufValue::Array(vec![GgufValue::String("a".into())]),
            ),
            ("tokenizer.ggml.add_eos_token", GgufValue::Uint8(1)),
        ]);
        assert!(matches!(
            Tokenizer::from_gguf(&bad_eos_flag),
            Err(GgufError::InvalidMetadataType { .. })
        ));

        // `"gpt2"` pre-tokenizer alias matches `"gpt-2"` / `"default"`, while `None` stays `None`.
        assert_eq!(
            Gpt2PreTokenizer::from_pre_key(Some("gpt2")),
            Gpt2PreTokenizer::Gpt2
        );
        assert_eq!(
            Gpt2PreTokenizer::from_pre_key(Some("gpt-2")),
            Gpt2PreTokenizer::Gpt2
        );
        assert_eq!(
            Gpt2PreTokenizer::from_pre_key(Some("default")),
            Gpt2PreTokenizer::Gpt2
        );
        assert_eq!(Gpt2PreTokenizer::from_pre_key(None), Gpt2PreTokenizer::None);

        let extra = ["'t", "do", "don", "don't", "Ġ1", "Ġ12", "Ġ123"];
        let merges = ["' t", "Ġ 1", "Ġ1 2", "Ġ12 3", "d o", "do n", "don 't"];
        let tok_alias = build_gpt2_tokenizer(&extra, &merges, Some("gpt2"));
        let tok_canon = build_gpt2_tokenizer(&extra, &merges, Some("gpt-2"));
        let tok_none = build_gpt2_tokenizer(&extra, &merges, None);
        // Under gpt2/gpt-2 pre-tokenization, "don't" splits before "'t", preventing "don 't" merge.
        assert_eq!(
            tok_alias.encode("don't 123", false).unwrap(),
            tok_canon.encode("don't 123", false).unwrap()
        );
        assert_ne!(
            tok_alias.encode("don't 123", false).unwrap(),
            tok_none.encode("don't 123", false).unwrap()
        );
    }

    #[test]
    fn spm_and_gpt2_torture_whitespace_newlines_multibyte_and_duplicate_merges() {
        for add_space in [true, false] {
            let tok = build_spm_tokenizer(
                &[
                    ("▁▁", -0.5),
                    ("▁hello", -0.5),
                    ("▁world", -0.5),
                    ("م", -2.0),
                    ("رح", -1.5),
                    ("با", -1.5),
                    ("你", -2.0),
                    ("好", -2.0),
                    ("🚀", -1.0),
                ],
                add_space,
            );
            for sample in [
                "",
                " ",
                "   ",
                "\t",
                "\n",
                " \n ",
                "a  b",
                "   hello   world   ",
                "\nhello\n",
                "\n\n",
                "مرحبا بالعالم",
                "你好世界",
                "🦀🚀✨",
                "Hi مرحبا 你好 🦀🚀✨  end!",
            ] {
                let ids = tok.encode(sample, false).unwrap();
                assert_eq!(tok.decode(&ids).unwrap(), sample);
            }
        }

        for pre in [
            None,
            Some("gpt2"),
            Some("gpt-2"),
            Some("qwen2"),
            Some("smollm2"),
            Some("llama-bpe"),
        ] {
            let tok = build_gpt2_tokenizer(&["ab", "bc", "ĠĠ"], &["a b", "b c", "a b", "Ġ Ġ"], pre);
            let abc = tok.encode("abc", false).unwrap();
            let pieces: Vec<&str> = abc.iter().map(|&id| tok.token_piece(id).unwrap()).collect();
            assert_eq!(pieces, vec!["ab", "c"]);

            for sample in [
                "",
                " ",
                "   ",
                "\t",
                "\n",
                " \n ",
                "a  b",
                "   hello   world   ",
                "\nhello\n",
                "Don't 'S 'RE 123456\r\n مرحبا 你好 🦀🚀✨ 👨‍👩‍👧‍👦",
            ] {
                let ids = tok.encode(sample, false).unwrap();
                assert_eq!(tok.decode(&ids).unwrap(), sample);
                let mut dec = tok.streaming_decoder();
                let mut streamed = String::new();
                for &id in &ids {
                    streamed.push_str(&dec.push(id).unwrap());
                }
                streamed.push_str(&dec.flush());
                assert_eq!(streamed, sample);
            }
        }
    }
}
