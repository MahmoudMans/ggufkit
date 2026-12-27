mod common;

use std::fs;

use common::{
    build_tiny_llama_gguf, build_tiny_qwen2_gguf, encode_f32, write_gguf_string,
    SyntheticGgufBuilder,
};
use ggufkit::gguf::{GgmlType, GgufFile, GgufValue, GgufValueType, GGUF_MAGIC, MAX_ARRAY_DEPTH};
use ggufkit::GgufError;
use tempfile::tempdir;

fn header_bytes(magic: [u8; 4], version: u32, tensor_count: u64, kv_count: u64) -> Vec<u8> {
    let mut buf = Vec::with_capacity(24);
    buf.extend_from_slice(&magic);
    buf.extend_from_slice(&version.to_le_bytes());
    buf.extend_from_slice(&tensor_count.to_le_bytes());
    buf.extend_from_slice(&kv_count.to_le_bytes());
    buf
}

#[test]
fn round_trips_v3_all_13_value_types_and_preserves_order() {
    let nested = GgufValue::Array(vec![
        GgufValue::Array(vec![GgufValue::Uint16(1), GgufValue::Uint16(2)]),
        GgufValue::Array(vec![]),
    ]);
    let builder = SyntheticGgufBuilder::new()
        .version(3)
        .add_kv("k.u8", GgufValue::Uint8(255))
        .add_kv("k.i8", GgufValue::Int8(-42))
        .add_kv("k.u16", GgufValue::Uint16(60_000))
        .add_kv("k.i16", GgufValue::Int16(-12_345))
        .add_kv("k.u32", GgufValue::Uint32(123_456))
        .add_kv("k.i32", GgufValue::Int32(-987_654))
        .add_kv("k.f32", GgufValue::Float32(3.5))
        .add_kv("k.bool", GgufValue::Bool(true))
        .add_kv("k.str", GgufValue::String("ggufkit".to_string()))
        .add_kv("k.u64", GgufValue::Uint64(9_000_000_000))
        .add_kv("k.i64", GgufValue::Int64(-9_000_000_000))
        .add_kv("k.f64", GgufValue::Float64(2.25))
        .add_kv("k.nested", nested)
        .add_tensor_raw(
            "demo.weight",
            vec![4, 2],
            GgmlType::F32,
            encode_f32(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
        );

    let dir = tempdir().unwrap();
    let path = builder.write_to_dir(dir.path(), "all_types_v3.gguf");
    let file = GgufFile::open(&path).expect("v3 file should open via mmap");

    assert_eq!(file.header().version, 3);
    assert_eq!(file.header().metadata_kv_count, 13);
    assert_eq!(file.header().tensor_count, 1);

    let keys: Vec<&str> = file.metadata().iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(
        keys,
        vec![
            "k.u8", "k.i8", "k.u16", "k.i16", "k.u32", "k.i32", "k.f32", "k.bool", "k.str",
            "k.u64", "k.i64", "k.f64", "k.nested",
        ]
    );

    assert_eq!(file.get_metadata("k.u8").unwrap().as_u8(), Some(255));
    assert_eq!(file.get_metadata("k.i8").unwrap().as_i8(), Some(-42));
    assert_eq!(file.get_metadata("k.u16").unwrap().as_u16(), Some(60_000));
    assert_eq!(file.get_metadata("k.i16").unwrap().as_i16(), Some(-12_345));
    assert_eq!(file.metadata_u32("k.u32").unwrap(), 123_456);
    assert_eq!(file.get_metadata("k.i32").unwrap().as_i32(), Some(-987_654));
    assert_eq!(file.metadata_f32("k.f32").unwrap(), 3.5);
    assert!(file.metadata_bool("k.bool").unwrap());
    assert_eq!(file.metadata_str("k.str").unwrap(), "ggufkit");
    assert_eq!(file.metadata_u64("k.u64").unwrap(), 9_000_000_000);
    assert_eq!(
        file.get_metadata("k.i64").unwrap().as_i64(),
        Some(-9_000_000_000)
    );
    assert_eq!(file.get_metadata("k.f64").unwrap().as_f64(), Some(2.25));

    let nested_parsed = file.get_metadata("k.nested").unwrap().as_array().unwrap();
    assert_eq!(nested_parsed.len(), 2);
    assert_eq!(nested_parsed[0].as_array().unwrap()[1].as_u16(), Some(2));
    assert!(nested_parsed[1].as_array().unwrap().is_empty());

    let tensor_bytes = file.tensor_data_by_name("demo.weight").unwrap();
    assert_eq!(tensor_bytes.len(), 32);
    let last_f32 = f32::from_le_bytes(tensor_bytes[28..32].try_into().unwrap());
    assert_eq!(last_f32, 7.0);
}

#[test]
fn round_trips_v2_and_custom_alignments() {
    let dir = tempdir().unwrap();
    for align in [64u32, 128u32] {
        let payload = encode_f32(&[1.0, 2.0, 3.0, 4.0]);
        let path = SyntheticGgufBuilder::new()
            .version(2)
            .alignment(align)
            .add_kv("general.architecture", GgufValue::String("llama".into()))
            .add_tensor_raw("t0", vec![4], GgmlType::F32, payload.clone())
            .write_to_dir(dir.path(), &format!("v2_align_{align}.gguf"));

        let file = GgufFile::open(&path).expect("v2 file should open");
        assert_eq!(file.header().version, 2);
        assert_eq!(file.alignment(), align as usize);
        assert_eq!(file.tensor_data_start() % u64::from(align), 0);
        assert_eq!(file.tensor_data_by_name("t0").unwrap(), payload.as_slice());
    }
}

#[test]
fn opens_tiny_2_layer_llama_and_qwen2_models_across_quant_types() {
    let dir = tempdir().unwrap();
    for quant in [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::Q8_0,
        GgmlType::Q4_0,
        GgmlType::Q4_K,
    ] {
        for tied in [false, true] {
            let bytes = build_tiny_llama_gguf(quant, tied);
            let path = dir.path().join(format!("llama_{quant}_{tied}.gguf"));
            fs::write(&path, bytes).unwrap();
            let file = GgufFile::open(&path).expect("llama fixture should parse");
            assert_eq!(file.metadata_str("general.architecture").unwrap(), "llama");
            assert_eq!(file.tensor_by_name("output.weight").is_none(), tied);
            for info in file.tensors() {
                let data = file.tensor_data(info).expect("tensor slice valid");
                assert_eq!(data.len() as u64, info.byte_size().unwrap());
            }
        }
    }

    let qwen_bytes = build_tiny_qwen2_gguf(GgmlType::Q8_0, true, true);
    let qwen_path = dir.path().join("qwen2_bias_tied.gguf");
    fs::write(&qwen_path, qwen_bytes).unwrap();
    let qwen = GgufFile::open(&qwen_path).expect("qwen2 fixture should parse");
    assert_eq!(qwen.metadata_str("general.architecture").unwrap(), "qwen2");
    assert!(qwen.tensor_by_name("output.weight").is_none());
    assert!(qwen.tensor_by_name("blk.0.attn_q.bias").is_some());
    assert!(qwen.tensor_by_name("blk.1.attn_v.bias").is_some());
    for info in qwen.tensors() {
        assert_eq!(
            qwen.tensor_data(info).unwrap().len() as u64,
            info.byte_size().unwrap()
        );
    }
}

#[test]
fn rejects_empty_truncated_bad_magic_and_bad_versions() {
    let dir = tempdir().unwrap();
    let empty_path = dir.path().join("empty.gguf");
    fs::write(&empty_path, []).unwrap();
    assert!(matches!(
        GgufFile::open(&empty_path),
        Err(GgufError::UnexpectedEof { .. })
    ));
    assert!(matches!(
        GgufFile::from_bytes(Vec::new()),
        Err(GgufError::UnexpectedEof { .. })
    ));

    for len in [3usize, 8, 23] {
        assert!(matches!(
            GgufFile::from_bytes(vec![0u8; len]),
            Err(GgufError::UnexpectedEof { .. })
        ));
    }

    assert!(matches!(
        GgufFile::from_bytes(header_bytes(*b"BAD!", 3, 0, 0)),
        Err(GgufError::InvalidMagic(_))
    ));
    for ver in [0u32, 1, 4, u32::MAX] {
        assert!(matches!(
            GgufFile::from_bytes(header_bytes(GGUF_MAGIC, ver, 0, 0)),
            Err(GgufError::UnsupportedVersion(v)) if v == ver
        ));
    }
}

#[test]
fn rejects_hostile_counts_lengths_bools_utf8_and_nesting() {
    // Huge metadata_kv_count
    assert!(matches!(
        GgufFile::from_bytes(header_bytes(GGUF_MAGIC, 3, 0, u64::MAX)),
        Err(GgufError::BoundsOverflow(_))
    ));

    // Huge tensor_count
    assert!(matches!(
        GgufFile::from_bytes(header_bytes(GGUF_MAGIC, 3, u64::MAX, 0)),
        Err(GgufError::BoundsOverflow(_))
    ));

    // Huge string length in KV key
    let mut bad_key_len = header_bytes(GGUF_MAGIC, 3, 0, 1);
    bad_key_len.extend_from_slice(&u64::MAX.to_le_bytes());
    assert!(GgufFile::from_bytes(bad_key_len).is_err());

    // Huge array counts
    for count in [u64::MAX, 1_000_000_000u64] {
        let mut buf = header_bytes(GGUF_MAGIC, 3, 0, 1);
        write_gguf_string(&mut buf, "a");
        buf.extend_from_slice(&(GgufValueType::Array as u32).to_le_bytes());
        buf.extend_from_slice(&(GgufValueType::Uint8 as u32).to_le_bytes());
        buf.extend_from_slice(&count.to_le_bytes());
        assert!(matches!(
            GgufFile::from_bytes(buf),
            Err(GgufError::BoundsOverflow(_))
        ));
    }

    // Deep recursive array > MAX_ARRAY_DEPTH
    let mut deep = header_bytes(GGUF_MAGIC, 3, 0, 1);
    write_gguf_string(&mut deep, "d");
    deep.extend_from_slice(&(GgufValueType::Array as u32).to_le_bytes());
    for _ in 0..=(MAX_ARRAY_DEPTH + 4) {
        deep.extend_from_slice(&(GgufValueType::Array as u32).to_le_bytes());
        deep.extend_from_slice(&1u64.to_le_bytes());
    }
    deep.extend_from_slice(&(GgufValueType::Uint8 as u32).to_le_bytes());
    deep.extend_from_slice(&0u64.to_le_bytes());
    assert!(matches!(
        GgufFile::from_bytes(deep),
        Err(GgufError::RecursionLimitExceeded(_))
    ));

    // Invalid bool values
    for bad in [2u8, 255u8] {
        let mut buf = header_bytes(GGUF_MAGIC, 3, 0, 1);
        write_gguf_string(&mut buf, "b");
        buf.extend_from_slice(&(GgufValueType::Bool as u32).to_le_bytes());
        buf.push(bad);
        assert!(matches!(
            GgufFile::from_bytes(buf),
            Err(GgufError::InvalidBool(v)) if v == bad
        ));
    }

    // Invalid UTF-8 in key
    let mut bad_key_utf8 = header_bytes(GGUF_MAGIC, 3, 0, 1);
    bad_key_utf8.extend_from_slice(&2u64.to_le_bytes());
    bad_key_utf8.extend_from_slice(&[0xC3, 0x28]);
    bad_key_utf8.extend_from_slice(&(GgufValueType::Uint8 as u32).to_le_bytes());
    bad_key_utf8.push(0);
    assert!(matches!(
        GgufFile::from_bytes(bad_key_utf8),
        Err(GgufError::InvalidUtf8)
    ));

    // Invalid UTF-8 in string value
    let mut bad_val_utf8 = header_bytes(GGUF_MAGIC, 3, 0, 1);
    write_gguf_string(&mut bad_val_utf8, "s");
    bad_val_utf8.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
    bad_val_utf8.extend_from_slice(&2u64.to_le_bytes());
    bad_val_utf8.extend_from_slice(&[0xFF, 0xFF]);
    assert!(matches!(
        GgufFile::from_bytes(bad_val_utf8),
        Err(GgufError::InvalidUtf8)
    ));

    // Unknown value type
    let mut unknown_vt = header_bytes(GGUF_MAGIC, 3, 0, 1);
    write_gguf_string(&mut unknown_vt, "x");
    unknown_vt.extend_from_slice(&99u32.to_le_bytes());
    assert!(matches!(
        GgufFile::from_bytes(unknown_vt),
        Err(GgufError::UnknownValueType(99))
    ));
}

#[test]
fn rejects_hostile_tensors_and_invalid_alignment() {
    let make_tensor_file = |dims: &[u64], ggml_type: u32, payload: &[u8]| -> Vec<u8> {
        let mut buf = header_bytes(GGUF_MAGIC, 3, 1, 0);
        write_gguf_string(&mut buf, "t");
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&ggml_type.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        let aligned = (buf.len() + 31) & !31;
        buf.resize(aligned, 0);
        buf.extend_from_slice(payload);
        buf
    };

    assert!(matches!(
        GgufFile::from_bytes(make_tensor_file(&[4], 999, &[])),
        Err(GgufError::UnknownGgmlType(999))
    ));
    assert!(matches!(
        GgufFile::from_bytes(make_tensor_file(&[], 0, &[])),
        Err(GgufError::InvalidTensorDimensions { .. })
    ));
    assert!(matches!(
        GgufFile::from_bytes(make_tensor_file(&[0], 0, &[])),
        Err(GgufError::InvalidTensorDimensions { .. })
    ));
    assert!(matches!(
        GgufFile::from_bytes(make_tensor_file(&[u64::MAX, 2], 0, &[])),
        Err(GgufError::BoundsOverflow(_))
    ));

    // n_dims = 99
    let mut high_rank = header_bytes(GGUF_MAGIC, 3, 1, 0);
    write_gguf_string(&mut high_rank, "t");
    high_rank.extend_from_slice(&99u32.to_le_bytes());
    high_rank.resize(high_rank.len() + 64, 0);
    assert!(matches!(
        GgufFile::from_bytes(high_rank),
        Err(GgufError::InvalidTensorDimensions { .. })
    ));

    // Invalid alignment 0 and 3
    for bad_align in [0u32, 3u32] {
        let mut buf = header_bytes(GGUF_MAGIC, 3, 0, 1);
        write_gguf_string(&mut buf, "general.alignment");
        buf.extend_from_slice(&(GgufValueType::Uint32 as u32).to_le_bytes());
        buf.extend_from_slice(&bad_align.to_le_bytes());
        assert!(matches!(
            GgufFile::from_bytes(buf),
            Err(GgufError::InvalidAlignment(v)) if v == bad_align as usize
        ));
    }

    // Truncated payload
    let short_file = GgufFile::from_bytes(make_tensor_file(&[4], 0, &[0u8; 8])).unwrap();
    assert!(matches!(
        short_file.tensor_data_by_name("t"),
        Err(GgufError::TensorOutOfBounds { .. })
    ));

    // Non-divisible Q4_0 element count
    let bad_block_file = GgufFile::from_bytes(make_tensor_file(&[30], 2, &[0u8; 18])).unwrap();
    assert!(matches!(
        bad_block_file.tensor_data_by_name("t"),
        Err(GgufError::TensorBlockAlignment { .. })
    ));
}
