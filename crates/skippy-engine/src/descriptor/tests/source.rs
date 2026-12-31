use super::*;

/// The example with one field of its model's source set, or removed.
fn with_source(field: &str, replacement: Option<Value>) -> Value {
    let mut value = example();
    let source = &mut value["models"][0]["source"];
    match replacement {
        Some(replacement) => source[field] = replacement,
        None => {
            source.as_object_mut().unwrap().remove(field);
        }
    }
    value
}

fn rejects_source(field: &'static str, bad: &str) {
    rejects(
        &with_source(field, Some(json!(bad))),
        DescriptorError::InvalidSource {
            field,
            value: bad.to_owned(),
        },
    );
}

#[test]
fn a_source_names_one_file_at_one_commit() {
    let descriptor = parse(&example()).unwrap();
    let source = descriptor.models()[0].source.as_ref().unwrap();
    assert_eq!(source.repo.as_str(), "neroued/Qwen3.8-27B-nvfp4-NInfer");
    assert_eq!(
        source.revision.as_str(),
        "2d8d5ac9d0ef7bb94905f6dd5b2a7827be1e64de"
    );
    assert_eq!(source.file.as_str(), "qwen3_8_27b_nvfp4.ninfer");
    assert_eq!(source.size_bytes.get(), 23_719_715_844);
}

#[test]
fn a_model_without_a_source_round_trips_without_the_field() {
    let mut value = example();
    value["models"][0].as_object_mut().unwrap().remove("source");
    let descriptor = parse(&value).unwrap();
    assert_eq!(descriptor.models()[0].source, None);
    let written: Value = serde_json::from_str(&descriptor.to_json().unwrap()).unwrap();
    assert_eq!(written, value);
}

#[test]
fn a_source_is_a_complete_closed_object() {
    for field in ["repo", "revision", "file", "size_bytes"] {
        malformed_containing(&with_source(field, None), "missing field");
        malformed_containing(&with_source(field, Some(Value::Null)), "null");
    }
    malformed_containing(&with_source("branch", Some(json!("main"))), "unknown field");
    let sources = [
        Value::Null,
        json!("neroued/Qwen3.8-27B-nvfp4-NInfer"),
        json!(["o/m", "0".repeat(40), "m.bin", 1]),
    ];
    for source in sources {
        let mut value = example();
        value["models"][0]["source"] = source;
        malformed_containing(&value, "invalid type");
    }
}

#[test]
fn repo_is_an_owner_and_a_name() {
    let longest = format!("{0}/{0}", "a".repeat(96));
    for good in ["o/m", "o_1/m.x-2", "TheOrg/Model-v0.2-GGUF", &longest] {
        assert!(SourceRepo::parse(good).is_ok(), "{good}");
    }
    let long = format!("o/{}", "a".repeat(97));
    for bad in [
        "", "m", "/m", "o/", "o/m/x", "../m", "o/..", "o/.m", "-o/m", "o/m.", "o/a..b", "o/a--b",
        "a--b/m", "o/m x", "o/m@main", "o/m:Q4", "o\\m/x", "o/m%2f", "o/é", "o/m\n", &long,
    ] {
        rejects_source("repo", bad);
    }
}

#[test]
fn revision_is_a_full_commit() {
    let commit = "0123456789abcdef0123456789abcdef01234567";
    assert!(SourceRevision::parse(commit).is_ok());
    let longer = format!("{commit}0");
    for bad in [
        "",
        "main",
        "v1.0",
        &commit[..39],
        &longer,
        &commit.to_uppercase(),
        &commit.replace('0', "g"),
    ] {
        rejects_source("revision", bad);
    }
}

#[test]
fn file_is_a_plain_path_inside_the_repo() {
    let longest = "a".repeat(256);
    for good in [
        "model.bin",
        "a/b/M-00001-of-00003.gguf",
        "m+lora.x",
        &longest,
    ] {
        assert!(SourceFile::parse(good).is_ok(), "{good}");
    }
    let long = "a".repeat(257);
    for bad in [
        "",
        "/etc/passwd",
        "a//b",
        "a/",
        "./a",
        "../a",
        "a/../b",
        "a/..b",
        ".hidden/a",
        "a/-b",
        "a.",
        "a\\b",
        "C:/a",
        "a b",
        "a?download=1",
        "a#b",
        "a%2fb",
        "a\0",
        "é.bin",
        &long,
    ] {
        rejects_source("file", bad);
    }
}

#[test]
fn size_is_a_positive_whole_number_of_bytes() {
    assert!(parse(&with_source("size_bytes", Some(json!(u64::MAX)))).is_ok());
    for bad in [json!(0), json!(-1), json!(1.5)] {
        malformed_containing(&with_source("size_bytes", Some(bad)), "invalid");
    }
    malformed_containing(&with_source("size_bytes", Some(json!("1"))), "invalid type");
}

#[test]
fn duplicate_source_keys_are_rejected() {
    let text = example().to_string();
    let doubled = text.replacen("\"repo\":", "\"repo\":\"o/m\",\"repo\":", 1);
    assert_ne!(doubled, text);
    match Descriptor::from_json(doubled.as_bytes()) {
        Err(DescriptorError::Malformed(message)) => assert!(message.contains("duplicate")),
        other => panic!("expected duplicate key error, got {other:?}"),
    }
}
