//! Opt-in real native planning gate; the fixture stays outside the repository.
#![allow(clippy::disallowed_methods, reason = "tests inspect/restore env")]

use skippy_api::{package, source, stage_admission, stage_load};
use skippy_package_format::{
    PackageManifest, TensorStorage, stage_admission::StageAdmissionDescriptor,
};
use std::path::PathBuf;

fn check_input_table(manifest: &PackageManifest, identity: &package::SkippyPackageIdentity) {
    let tensors = &manifest.tensor_catalog.entries;
    let Some(TensorStorage::Owned {
        stored_length,
        data_offset,
        artifact_id,
        ..
    }) = tensors
        .iter()
        .find(|tensor| tensor.name == "token_embd.weight")
        .map(|tensor| &tensor.storage)
    else {
        return;
    };
    // The direct scan includes padding between tensors. A shard may end
    // with the input table, in which case the boundary is the end of file.
    let artifact = manifest
        .artifact_catalog
        .entries
        .iter()
        .find(|a| a.id == *artifact_id)
        .unwrap();
    let end = tensors
        .iter()
        .filter_map(|tensor| match &tensor.storage {
            TensorStorage::Owned {
                artifact_id: owner,
                data_offset: offset,
                ..
            } if owner == artifact_id && offset > data_offset => Some(*offset),
            _ => None,
        })
        .min()
        .unwrap_or(artifact.byte_size);
    let lookup = package::input_lookup_bytes(identity);
    assert!(lookup >= *stored_length);
    assert_eq!(lookup, end - *data_offset);
}

#[test]
#[ignore = "requires SKIPPY_TEST_GGUF_PATH and a prepared static native runtime"]
fn real_direct_model_admits_two_stages_with_exact_tensor_and_frontier_bindings() {
    let path =
        PathBuf::from(std::env::var_os("SKIPPY_TEST_GGUF_PATH").expect("model fixture path"));
    let identity = source::synthetic_direct_gguf_package("pinned-model", &path).unwrap();
    let (manifest, _) =
        source::planning::direct_gguf_planning_manifest_from_identity("pinned-model", &identity)
            .unwrap();
    assert!(identity.layer_count >= 2);
    check_input_table(&manifest, &identity);
    let tail = package::split_tail_bytes(&identity).expect("direct GGUF tail");
    // The locator can sit inside an unrelated package. The identity's
    // ordered source files remain authoritative for a direct GGUF.
    let other = tempfile::tempdir().unwrap();
    std::fs::write(other.path().join("model-package.json"), b"{}").unwrap();
    let mut nested = identity.clone();
    nested.source_model_path = other.path().join("nested/model.gguf");
    check_input_table(&manifest, &nested);
    assert_eq!(
        package::token_embedding(&nested),
        package::token_embedding(&identity)
    );
    assert_eq!(
        package::split_dflash_borrowed_tensor_bytes(&nested),
        package::split_dflash_borrowed_tensor_bytes(&identity)
    );
    assert_eq!(package::split_tail_bytes(&nested), Some(tail.clone()));
    let meta = skippy_model_artifact::gguf::scan_gguf_compact_meta(&path).unwrap();
    assert_eq!(tail.len(), meta.nextn_predict_layers as usize + 1);
    assert!(tail.iter().sum::<u64>() <= *identity.layer_weight_bytes.last().unwrap());
    if let Some(TensorStorage::Owned { stored_length, .. }) = manifest
        .tensor_catalog
        .entries
        .iter()
        .find(|tensor| tensor.name == "output.weight")
        .or_else(|| {
            manifest
                .tensor_catalog
                .entries
                .iter()
                .find(|tensor| tensor.name == "token_embd.weight")
        })
        .map(|tensor| &tensor.storage)
    {
        assert!(tail.last().unwrap() >= stored_length);
    }
    let middle = identity.layer_count / 2;
    let profiles = [
        stage_admission::StagePlannerProfile {
            profile_id: "decode".into(),
            n_tokens: 1,
            n_sequences: 1,
            n_outputs: 1,
            n_recurrent_rollback_sequences: 0,
        },
        stage_admission::StagePlannerProfile {
            profile_id: "prefill".into(),
            n_tokens: 8,
            n_sequences: 1,
            n_outputs: 8,
            n_recurrent_rollback_sequences: 0,
        },
    ];
    let admissions = stage_admission::realize_direct_gguf_stage_admissions(
        "pinned-model",
        &identity,
        &[(0, middle), (middle, identity.layer_count)],
        &profiles,
        "skippy-graph-configuration:v1:api-test",
        "skippy-backend:cpu:v1",
    )
    .unwrap();
    assert_eq!(admissions.len(), 2);
    assert_ne!(admissions[0].plan_id, admissions[1].plan_id);
    let mut limits = Vec::new();
    for admission in &admissions {
        assert_eq!(admission.package_id, manifest.package_id);
        assert!(
            !stage_load::admitted_resident_tensor_names(admission, &manifest)
                .unwrap()
                .is_empty()
        );
        stage_load::admitted_activation_frontier(admission).unwrap();
        let resolution = manifest
            .resolve_stage_admission(&StageAdmissionDescriptor {
                package_id: admission.package_id.clone(),
                resident_tensor_ids: admission.resident_tensor_ids.clone(),
                sidecars: Vec::new(),
            })
            .unwrap();
        limits.push(resolution.distinct_owned_stored_bytes);
    }
    let admit = |limits: &[u64]| {
        stage_admission::realize_direct_gguf_stage_admissions_with_limits(
            "pinned-model",
            &identity,
            &[(0, middle), (middle, identity.layer_count)],
            &profiles,
            "skippy-graph-configuration:v1:api-test",
            "skippy-backend:cpu:v1",
            Some(limits),
        )
    };
    assert_eq!(admit(&limits).unwrap().len(), 2);
    limits[1] = limits[1].checked_sub(1).expect("non-empty final stage");
    let error = admit(&limits).unwrap_err();
    assert!(error.to_string().contains("stage 1 needs"), "{error:#}");
    let first = stage_load::admitted_activation_frontier(&admissions[0]).unwrap();
    let second = stage_load::admitted_activation_frontier(&admissions[1]).unwrap();
    assert!(!first.activation_exports.is_empty());
    assert_eq!(first.activation_exports, second.activation_imports);
    assert_eq!(
        first.activation_export_bindings,
        second.activation_import_bindings
    );
}
