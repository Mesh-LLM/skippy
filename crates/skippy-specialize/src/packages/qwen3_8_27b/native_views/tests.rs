use super::*;
use crate::artifact::ninfer::{Binding, Object as PhysicalObject, Part};
use serde_json::json;

fn fp8_directory() -> Directory {
    serde_json::from_value(json!({
        "components": {"text": {"config": {}}},
        "objects": [{"id":"packed","kind":"tensor","format":"fp8_e4m3fn_row_bf16",
           "layout":"row_scale_v1","shape":[4,2],"bytes":264,"offset":0}],
        "bindings": {
            "text/query":{"parts":[{"object":"packed","range":[4,8]}]},
            "text/gate":{"parts":[{"object":"packed","range":[0,4]}]}
        },
        "uses": [], "files": [{"path":null,"payload_bytes":264}]
    }))
    .unwrap()
}

#[test]
fn fused_fp8_permutation_applies_to_both_code_and_scale_planes() {
    let directory = fp8_directory();
    let mut builder = Builder::new(&directory).unwrap();
    builder
        .fp8(
            &["text/query".into(), "text/gate".into()],
            "projection",
            4,
            2,
        )
        .unwrap();
    let [codes, scales] = builder.views.as_slice() else {
        panic!("expected code and scale views")
    };
    assert_eq!(codes.offset, 0);
    assert_eq!(scales.offset, 256);
    let bytes = [1, 2, 3, 4, 5, 6, 7, 8];
    for view in [codes, scales] {
        assert_eq!(view.materialize(&bytes).unwrap(), [5, 6, 7, 8, 1, 2, 3, 4]);
    }
}

#[test]
fn target_view_rejects_wrong_layout_and_partial_rows() {
    let mut directory = fp8_directory();
    let PhysicalObject { layout, .. } = &mut directory.objects[0];
    *layout = Some("contiguous_le_v1".into());
    let error = Builder::new(&directory)
        .unwrap()
        .fp8(&["text/query".into()], "query", 2, 2)
        .unwrap_err();
    assert!(error.to_string().contains("FP8 storage format"));

    let mut directory = fp8_directory();
    directory.bindings.insert(
        "text/query".into(),
        Binding::Parts {
            parts: vec![Part {
                object: "packed".into(),
                range: [1, 5],
            }],
        },
    );
    let error = Builder::new(&directory)
        .unwrap()
        .fp8(&["text/query".into()], "query", 2, 2)
        .unwrap_err();
    assert!(error.to_string().contains("complete rows"));
}

#[test]
fn target_component_architecture_must_match() {
    let error = plan(&fp8_directory()).unwrap_err();
    assert!(error.to_string().contains("text component identity"));
}
