//! Model-backed coverage of whole-state exports of resident prefixes.
use super::*;

#[test]
#[ignore = "requires SKIPPY_WARMUP_STAGE_CONFIG and a local causal GGUF"]
fn a_borrowed_copy_exports_the_whole_state_of_its_prefix_and_frees_its_lane() -> Result<()> {
    skippy_runtime::test_support::require_native_runtime();
    let path = std::env::var_os("SKIPPY_WARMUP_STAGE_CONFIG")
        .context("set SKIPPY_WARMUP_STAGE_CONFIG to a full causal-model stage config")?;
    let mut config: StageConfig = serde_json::from_slice(&std::fs::read(path)?)?;
    config.lane_count = 2;
    config.cache_idle_slots = None;
    let runtime =
        crate::runtime_state::load_runtime(&config)?.context("fixture must load a native model")?;
    let mut runtime = runtime.lock().unwrap();
    let history = [1, 2, 3, 4, 5];
    for token in history {
        runtime.session("request")?.decode_step(token)?;
    }
    let sequence = i32::try_from(2 * runtime.lane_count())?;
    runtime.save_resident_prefix("request", sequence, history.len() as u64)?;
    let layers = (
        i32::try_from(runtime.model_layer_start())?,
        i32::try_from(runtime.model_layer_end())?,
    );
    let expected = runtime
        .model
        .create_session_from_resident_prefix(sequence, &history)?
        .export_full_state(layers.0, layers.1)?;

    let (exported, reserved) = runtime
        .export_resident_full_state(sequence, &history, Some)?
        .context("no lane was free to borrow the prefix")?;

    // the same bytes a lane created from the prefix exports, down to the reserved size
    assert_eq!(reserved, exported.len() as u64);
    assert_eq!(exported, expected);
    assert_eq!(runtime.free_lane_indices, [1]);
    runtime.drop_session_timed("request")?;
    Ok(())
}
