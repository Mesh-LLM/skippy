//! Repeated greedy requests on a real split with a standalone N-gram proposer.

use super::split::{partition, source, terminal};
use super::*;

/// Three numbered rows, then the start of a fourth. Its tail ("4", ":", " one")
/// occurs nowhere earlier, so the first token decodes serially. The rest of the
/// row repeats the earlier ones and is drafted, and the next row number is new
/// again, so decoding returns to serial steps after accepted windows.
fn numbered_rows() -> String {
    let words = "one two three four five six seven eight nine ten";
    let mut prompt = String::new();
    for row in 1..=3 {
        prompt.push_str(&format!("Row {row}: {words}.\n"));
    }
    prompt.push_str("Row 4: one");
    prompt
}

/// A repeated greedy request returns the first answer, although the tokens that
/// answer committed come from both serial steps and verified N-gram windows.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "requires SKIPPY_DECISION_MODEL: a real split-capable causal GGUF"]
async fn split_ngram_repeats_the_first_greedy_answer() -> Result<()> {
    let config = StageConfig {
        // A verify window must fit one microbatch: its activations leave the
        // first stage in one export.
        n_batch: Some(128),
        n_ubatch: Some(128),
        ..reference_config()?
    };
    let model = config.model_id.clone();
    let [first, last] = partition(&config)?;
    // A restored prefix answers its first token straight to stage 0.
    let returns =
        crate::binary_transport::PredictionReturnListener::start(first.bind_addr.parse()?)?;
    let handle = terminal(last).await?;
    let mut backend = source(first)?;
    {
        let backend = Arc::get_mut(&mut backend).context("the backend has one owner")?;
        backend.speculative_window = 4;
        backend.ngram_max = 4;
        backend.speculative = SpeculativeDecodeConfig {
            effective_strategy: "ngram-suffix".into(),
            ngram: Some(NgramProposalConfig {
                kind: NgramProposerKind::Suffix,
                min_ngram: 3,
                max_ngram: 8,
                max_proposal_tokens: 4,
            }),
            ..SpeculativeDecodeConfig::default()
        };
        backend.speculative.validate()?;
        assert_eq!(backend.speculative.verify_window.pipeline_depth, 1);
        let InferenceBackendMode::EmbeddedStageZero {
            prediction_returns, ..
        } = &mut backend.mode
        else {
            bail!("the backend is stage 0 of a split");
        };
        *prediction_returns = Some(returns.hub());
    }
    let body = json!({
        "model": model,
        "prompt": numbered_rows(),
        "max_tokens": 40,
        "ignore_eos": true,
        "temperature": 0
    });

    let (status, answer) = post_route(backend.clone(), "/v1/completions", body.clone()).await?;
    assert_eq!(status, StatusCode::OK, "{answer}");
    let text = answer["choices"][0]["text"].as_str().context("text")?;
    // Without an accepted window followed by a serial step, the repeats below
    // would say nothing about how windows are remembered.
    assert!(
        answer["timings"]["speculative_accepted_n"]
            .as_u64()
            .is_some_and(|accepted| accepted > 0),
        "the model must repeat the row: {answer}"
    );
    assert!(
        text.contains("Row 5:"),
        "the model must start a new row: {answer}"
    );

    for _ in 0..2 {
        let (status, repeat) = post_route(backend.clone(), "/v1/completions", body.clone()).await?;
        assert_eq!(status, StatusCode::OK, "{repeat}");
        assert_eq!(repeat["choices"][0]["text"], text, "{repeat}");
        assert!(
            repeat["usage"]["prompt_tokens_details"]["cached_tokens"]
                .as_u64()
                .is_some_and(|cached| cached > 0),
            "the repeat must start from cached state: {repeat}"
        );
    }
    drop(backend);
    handle.shutdown().await?;
    drop(returns);
    Ok(())
}
