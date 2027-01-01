use super::support::*;
use super::*;
use skippy_inference_api::chat::ChatCompletionRequest;

/// The parts of a parser that reads an answer after the generation prompt
/// `A:`, as the metadata of a rendered prompt holds it.
const PARTS: &str = r#"[
    {"type":"literal","literal":"A:"},
    {"type":"space"},
    {"type":"until","branches":[],"include":false,"optional":false,"content":18446744073709551615},
    {"type":"tag","child":2,"tag":"content"},
    {"type":"literal","literal":"<think>"},
    {"type":"literal","literal":"</think>"},
    {"type":"until","branches":[{"delimiter":5,"rest":18446744073709551615}],"include":false,"optional":false,"content":18446744073709551615},
    {"type":"tag","child":6,"tag":"reasoning"},
    {"type":"sequence","children":[4,7,5]},
    {"type":"repetition","child":8,"min_count":0,"max_count":1}"#;
/// Skips the whitespace before the answer, as the parsers of Qwen3-Coder and
/// Granite 3.3 do.
const SKIPS_SPACE: &str = "0,1,3";
const MAY_THINK: &str = "0,9,3";
const SKIPS_SPACE_MAY_THINK: &str = "0,1,9,3";
const PLAIN: &str = "0,3";

fn metadata(generation_prompt: &str, parser: &str) -> String {
    let parser = format!(
        r#"{{"parsers":{PARTS},{{"type":"sequence","children":[{parser}]}}],"rules":{{}},"root":10,"tokens":{{}}}}"#
    );
    json!({
        "chat_format": 2,
        "generation_prompt": generation_prompt,
        "chat_parser": parser,
    })
    .to_string()
}

fn request(fields: Value) -> Result<GenerationRequest> {
    let mut body = json!({
        "model": "continued-text",
        "messages": [{"role": "user", "content": "Hi"}],
        "stream": true,
    });
    body.as_object_mut()
        .context("request")?
        .extend(fields.as_object().context("fields")?.clone());
    Ok(serde_json::from_value::<ChatCompletionRequest>(body)?.into())
}

/// The reasoning and content that the stream sends while the model writes
/// `pieces`. The same text sent whole must read the same.
fn sent(
    backend: &StageOpenAiBackend,
    request: &GenerationRequest,
    metadata: &str,
    pieces: &[&str],
) -> Result<(String, String)> {
    let text = pieces.concat();
    let whole = backend
        .parse_chat_output(&text, request, Some(metadata), false)?
        .context("parsed answer")?;
    let mut parser =
        ChatOutputStreamParser::new(backend.clone(), request.clone(), metadata.into(), true)?;
    let mut events = Vec::new();
    for piece in pieces {
        events.extend(parser.push_delta(piece)?);
    }
    events.extend(parser.finish(&text, FinishReason::Stop)?.0);
    let mut streamed = (String::new(), String::new());
    for event in events {
        match event {
            GenerationStreamEvent::ReasoningDelta(delta) => streamed.0.push_str(&delta),
            GenerationStreamEvent::Delta(delta) => streamed.1.push_str(&delta),
            _ => bail!("only text is expected"),
        }
    }
    let whole = (
        whole.reasoning_content.unwrap_or_default(),
        whole.content.unwrap_or_default(),
    );
    assert_eq!(streamed, whole, "{pieces:?}");
    Ok(whole)
}

#[test]
fn the_new_text_of_a_continued_answer_keeps_its_whitespace() -> Result<()> {
    let runtime = Arc::new(Mutex::new(RuntimeState::new_modelless_for_test(1)));
    let backend = openai_backend_on(runtime, prefix_cache_test_config(), "continued-text")?;
    let request = request(json!({}))?;
    let read = |metadata: &str, pieces: &[&str]| sent(&backend, &request, metadata, pieces);
    let content = |text: &str| (String::new(), text.to_string());

    // The second generation prompt ends with a line break that its parser
    // takes for the start of the answer.
    for (generation_prompt, parser) in [
        ("A:", SKIPS_SPACE),
        ("A:\n", PLAIN),
        ("A:", MAY_THINK),
        ("A:\n", SKIPS_SPACE_MAY_THINK),
    ] {
        let metadata = backend.with_continued_text(&request, metadata(generation_prompt, parser));
        for pieces in [
            [" of", " the", " week"],
            ["ys", " of", " the"],
            ["\n\n", "- one\n", "- two\n"],
            [" ", "\n", " one"],
            [" ", "", ""],
            ["", "", ""],
        ] {
            assert_eq!(read(&metadata, &pieces)?, content(&pieces.concat()));
        }
        if ![MAY_THINK, SKIPS_SPACE_MAY_THINK].contains(&parser) {
            continue;
        }
        // A model that still thinks after the text it was given, or writes an
        // empty block.
        for (thought, answer) in [
            ("Why", "\n\nSo"),
            ("", "\n\nSo"),
            ("\n\n", "\n\nSo"),
            ("", "\n\n"),
        ] {
            assert_eq!(
                read(&metadata, &["\n<think>", thought, "</think>", answer])?,
                (thought.trim().to_string(), format!("\n{answer}"))
            );
        }
    }

    // An answer from its start reads as the parser has it.
    let pieces = [" of", " the", " week"];
    assert_eq!(
        read(&metadata("A:", SKIPS_SPACE), &pieces)?,
        content("of the week")
    );
    assert_eq!(
        read(&metadata("A:\n", PLAIN), &pieces)?,
        content("\n of the week")
    );
    Ok(())
}

/// A template with optional reasoning: its parser skips the whitespace before
/// an answer.
const TEMPLATE: &str = r"{%- for message in messages -%}
{{- '<|im_start|>' + message.role + '\n' -}}
{%- if message.role == 'assistant' and message.reasoning_content -%}
{{- '<think>\n' + message.reasoning_content + '\n</think>\n\n' -}}
{%- endif -%}
{{- message.content + '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}{%- endif -%}";

#[test]
#[ignore = "requires SKIPPY_CHAT_PARSER_TEST_MODEL: a native fixture"]
fn the_answer_after_a_text_prefill_is_a_continued_one() -> Result<()> {
    let path = env::var_os("SKIPPY_CHAT_PARSER_TEST_MODEL")
        .context("SKIPPY_CHAT_PARSER_TEST_MODEL is required")?;
    let backend = local_openai_backend(
        StageConfig {
            model_path: Some(path.to_string_lossy().into_owned()),
            layer_start: 0,
            layer_end: 2,
            lane_count: 1,
            ctx_size: 128,
            n_gpu_layers: 0,
            native_mtp_enabled: false,
            ..prefix_cache_test_config()
        },
        "continued-text",
    )?;
    let defaults = EmbeddedOpenAiRequestDefaults {
        chat_template: Some(TEMPLATE.to_string()),
        ..EmbeddedOpenAiRequestDefaults::default()
    };
    // Blank text leaves the model at the start of its answer.
    for (fields, new) in [
        (json!({"prefill_assistant": "The days"}), " of the week"),
        (json!({"prefill_assistant": " "}), "of the week"),
        (json!({}), "of the week"),
    ] {
        let mut request = request(fields.clone())?;
        apply_chat_request_defaults(&mut request, &defaults)?;
        let options = chat_template_options(&request, &defaults)?;
        let prompt = backend.prepare_chat_prompt(&request, options)?;
        let prefill = fields["prefill_assistant"].as_str().unwrap_or_default();
        assert!(
            prompt
                .text
                .ends_with(&format!("<|im_start|>assistant\n{prefill}"))
        );
        let metadata = prompt.chat_parse_metadata.context("chat metadata")?;
        assert_eq!(
            sent(&backend, &request, &metadata, &[" of", " the", " week"])?,
            (String::new(), new.to_string()),
            "{fields}"
        );
    }
    Ok(())
}
