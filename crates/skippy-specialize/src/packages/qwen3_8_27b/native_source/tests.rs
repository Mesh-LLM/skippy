use super::*;
use std::io::{Seek, SeekFrom};

#[test]
fn pin_requires_both_the_exact_length_and_sha256() {
    validate_source_pin(native_views::SOURCE_BYTES, native_views::SOURCE_SHA256).unwrap();
    let error = validate_source_pin(native_views::SOURCE_BYTES, &"0".repeat(64)).unwrap_err();
    assert!(error.to_string().contains("SHA256"));
    let error = validate_source_pin(native_views::SOURCE_BYTES - 1, native_views::SOURCE_SHA256)
        .unwrap_err();
    assert!(error.to_string().contains("byte count"));
}

#[test]
fn canonical_copy_rechecks_transformed_bytes_on_the_retained_file() {
    use super::super::native_views::Transform;
    use crate::artifact::schema::DType;
    let raw = serde_json::to_vec(&serde_json::json!({
        "components":{"text":{"config":{}}},
        "objects":[{"id":"storage","kind":"resource","encoding":"raw_bytes_v1","offset":0,"bytes":6}],
        "bindings":{},"uses":[],"files":[{"path":null,"payload_bytes":6}]
    })).unwrap();
    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(b"NINFER\0\x03").unwrap();
    file.write_all(&(raw.len() as u64).to_le_bytes()).unwrap();
    file.write_all(&[0; 16]).unwrap();
    file.write_all(&raw).unwrap();
    file.write_all(&vec![0; 4096 - 32 - raw.len()]).unwrap();
    file.write_all(&[1, 2, 3, 4, 5, 6]).unwrap();
    let mut source = NinferArtifact::open(file.path()).unwrap();
    let view = View {
        name: "tensors/a".into(),
        dtype: DType::U8,
        shape: vec![6],
        storage: "storage".into(),
        offset: 0,
        source_bytes: 6,
        bytes: 6,
        transform: Transform::Rows {
            row_bytes: 2,
            order: vec![2, 0, 1],
        },
    };
    let recipe = recipe_bytes(&raw).unwrap();
    let directory = canonical_directory(&mut source, std::slice::from_ref(&view), &recipe).unwrap();
    let expected = &directory.objects[1].sha256;
    let mut output = Vec::new();
    copy_view(&mut source, &view, &mut output, Some(expected)).unwrap();
    assert_eq!(output, [5, 6, 1, 2, 3, 4]);
    file.seek(SeekFrom::Start(4096)).unwrap();
    file.write_all(&[42]).unwrap();
    let error = copy_view(&mut source, &view, &mut Vec::new(), Some(expected)).unwrap_err();
    assert!(error.to_string().contains("checksum mismatch"));
}
