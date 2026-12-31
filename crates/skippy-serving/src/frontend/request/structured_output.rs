use super::*;
use skippy_inference_api::generation::ResponseFormat;

mod schema;

fn structured_output_string(
    request: &GenerationRequest,
    name: &str,
) -> InferenceResult<Option<String>> {
    let value = bounded_optional_string_extra(&request.extra, name)?;
    if value.is_some()
        && request
            .extra
            .get("json_schema")
            .is_some_and(|value| !value.is_null())
    {
        return Err(InferenceError::invalid_request(
            "grammar and json_schema cannot both be set",
        ));
    }
    if let Some(grammar) = value.as_deref() {
        crate::grammar_bounds::check_grammar(grammar).map_err(InferenceError::invalid_request)?;
    }
    Ok(value)
}

fn structured_output_json(
    request: &GenerationRequest,
    name: &str,
) -> InferenceResult<Option<String>> {
    request
        .extra
        .get(name)
        .filter(|value| !value.is_null())
        .map(|value| {
            if !value.is_object() {
                return Err(InferenceError::invalid_request(
                    "json_schema must be an object",
                ));
            }
            serialize_bounded_native_parser_json("json_schema", value)
        })
        .transpose()
}

pub(super) fn resolve(
    request: &GenerationRequest,
) -> InferenceResult<(Option<String>, Option<String>)> {
    let grammar = structured_output_string(request, "grammar")?;
    let legacy_schema = structured_output_json(request, "json_schema")?;
    let Some(format) = request.response_format.as_ref().filter(|v| !v.is_null()) else {
        return Ok((grammar, legacy_schema));
    };
    let schema = match format.get("type").and_then(Value::as_str) {
        Some("text") => return Ok((grammar, legacy_schema)),
        Some("json_object") => r#"{"type":"object"}"#,
        Some("json_schema") => response_schema(format)?,
        _ => return Err(invalid("unsupported response_format type")),
    };
    if grammar.is_some() || legacy_schema.is_some() {
        return Err(invalid(
            "response_format cannot be combined with grammar or json_schema",
        ));
    }
    Ok((None, Some(schema.to_string())))
}

/// The schema of a `json_schema` format as native JSON text, with its members
/// in client order: the converter writes object members in that order.
fn response_schema(format: &ResponseFormat) -> InferenceResult<&str> {
    let wrapper = format
        .get("json_schema")
        .filter(|v| v.is_object())
        .ok_or_else(|| invalid("json_schema format requires a json_schema object"))?;
    if wrapper
        .get("name")
        .and_then(Value::as_str)
        .is_none_or(str::is_empty)
    {
        return Err(invalid("json_schema format requires a nonempty name"));
    }
    let strict = match wrapper.get("strict") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(strict)) => *strict,
        Some(_) => return Err(invalid("json_schema strict must be a boolean")),
    };
    let Some(text) = format.schema_json() else {
        return Ok(ANY_JSON_SCHEMA);
    };
    ensure_native_parser_bound("response_format", text)
        .map_err(|error| error.with_param("response_format"))?;
    // The check reads what the converter gets, not the schema as sent.
    let schema: Value = serde_json::from_str(text)
        .ok()
        .filter(Value::is_object)
        .ok_or_else(|| invalid("json_schema format requires a schema object"))?;
    schema::validate(&schema, strict)?;
    if schema::accepts_any_value(&schema) {
        return Ok(ANY_JSON_SCHEMA);
    }
    Ok(text)
}

/// Any JSON value. The native chat path reads an empty root schema as no
/// constraint at all.
const ANY_JSON_SCHEMA: &str = r#"{"type":["object","array","string","number","boolean","null"]}"#;

fn invalid(message: &str) -> InferenceError {
    InferenceError::invalid_request(message.to_string()).with_param("response_format")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use skippy_inference_api::chat::ChatCompletionRequest;

    fn request(extra: Value) -> GenerationRequest {
        let mut value = json!({"model":"test", "messages":[{"role":"user","content":"hi"}]});
        value
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        serde_json::from_value::<ChatCompletionRequest>(value)
            .unwrap()
            .into()
    }

    #[test]
    fn standard_formats_reach_native_schema_options() {
        let schema = json!({"type":"object", "properties":{"answer":{"type":"integer","const":7}}, "additionalProperties":false});
        let request = request(
            json!({"response_format":{"type":"json_schema","json_schema":{
                "name":"answer", "strict":true, "schema":schema
            }}}),
        );
        let options = super::super::chat_template_options(
            &request,
            &EmbeddedOpenAiRequestDefaults::default(),
        )
        .unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(options.json_schema.as_ref().unwrap()).unwrap(),
            schema
        );
        assert!(options.grammar.is_none());
        let (_, schema) = resolve(&self::request(
            json!({"response_format":{"type":"json_object"}}),
        ))
        .unwrap();
        assert_eq!(schema.as_deref(), Some("{\"type\":\"object\"}"));
    }

    #[test]
    fn schema_members_reach_native_options_in_client_order() {
        let schema = r#"{"type":"object","properties":{"steps":{"type":"string"},"final_answer":{"type":"boolean"}},"required":["steps","final_answer"],"additionalProperties":false}"#;
        let body = format!(
            r#"{{"model":"test","messages":[{{"role":"user","content":"hi"}}],"response_format":{{"type":"json_schema","json_schema":{{"name":"r","strict":true,"schema":{schema}}}}}}}"#
        );
        let request: GenerationRequest = serde_json::from_str::<ChatCompletionRequest>(&body)
            .unwrap()
            .into();
        let options = super::super::chat_template_options(
            &request,
            &EmbeddedOpenAiRequestDefaults::default(),
        )
        .unwrap();
        assert_eq!(options.json_schema.as_deref(), Some(schema));
    }

    #[test]
    fn strictness_and_references_shape_the_native_schema() {
        let resolve_schema = |strict: Value, schema: Value| {
            resolve(&request(json!({"response_format":{"type":"json_schema",
                "json_schema":{"name":"x","strict":strict,"schema":schema}}})))
        };
        let open = json!({"type":"object"});
        for strict in [json!(null), json!(false)] {
            let (_, schema) = resolve_schema(strict, open.clone()).unwrap();
            assert_eq!(schema.as_deref(), Some(r#"{"type":"object"}"#));
        }
        let refused = resolve_schema(json!(true), open).unwrap_err();
        assert_eq!(refused.status(), 400);
        assert_eq!(
            refused.body().error.param.as_deref(),
            Some("response_format")
        );

        let referenced = json!({"$ref":"#/$defs/A","$defs":{"A":{"type":"string"}}});
        let (_, schema) = resolve_schema(json!(true), referenced.clone()).unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&schema.unwrap()).unwrap(),
            referenced
        );
    }

    #[test]
    fn a_nullable_type_admits_null_in_the_native_schema() {
        let resolve_schema = |schema: Value| {
            resolve(&request(json!({"response_format":{"type":"json_schema",
                "json_schema":{"name":"x","strict":true,"schema":schema}}})))
            .map(|(_, schema)| serde_json::from_str::<Value>(&schema.unwrap()).unwrap())
        };
        let person = |phone: Value| {
            json!({"type":"object","properties":{"phone":phone},"required":["phone"],
                "additionalProperties":false})
        };
        assert_eq!(
            resolve_schema(person(json!({"type":"string","nullable":true}))).unwrap(),
            person(json!({"type":["string","null"]}))
        );
        for unsupported in [
            json!({"nullable":true}),
            json!({"enum":["a"],"nullable":true}),
            json!({"type":["string","null"],"nullable":true}),
            json!({"anyOf":[{"type":"string"}],"nullable":true}),
        ] {
            let refused = resolve_schema(person(unsupported.clone())).unwrap_err();
            assert_eq!(refused.status(), 400, "{unsupported}");
            let message = refused.body().error.message;
            assert!(message.contains("nullable"), "{unsupported}: {message}");
        }
    }

    #[test]
    fn rejects_ambiguous_and_malformed_formats() {
        for extra in [
            json!({"response_format":{"type":"json_object"}, "grammar":"root ::= \"a\""}),
            json!({"response_format":{"type":"json_object"}, "json_schema":{"type":"object"}}),
            json!({"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":null}}}),
            json!({"response_format":{"type":"json_schema","json_schema":{"schema":{}}}}),
            json!({"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":{},"strict":1}}}),
            json!({"response_format":{"type":"unknown"}}),
        ] {
            assert!(resolve(&request(extra.clone())).is_err(), "{extra}");
        }
    }

    #[test]
    fn explicit_format_suppresses_deployment_grammar_defaults() {
        let defaults = EmbeddedOpenAiRequestDefaults {
            grammar: Some(json!("root ::= \"default\"")),
            ..EmbeddedOpenAiRequestDefaults::default()
        };
        for format in [json!({"type":"text"}), json!({"type":"json_object"})] {
            let mut request = request(json!({"response_format":format}));
            super::super::apply_chat_request_defaults(&mut request, &defaults).unwrap();
            assert!(!request.extra.contains_key("grammar"));
            resolve(&request).unwrap();
        }
    }

    #[test]
    fn responses_text_format_suppresses_deployment_defaults_after_translation() {
        let mut body = json!({
            "model":"test", "input":"hi", "text":{"format":{"type":"text"}}
        });
        skippy_inference_api::responses::normalize_openai_compat_request(
            "/v1/responses",
            &mut body,
        )
        .unwrap();
        let mut request: GenerationRequest = serde_json::from_value::<ChatCompletionRequest>(body)
            .unwrap()
            .into();
        let defaults = EmbeddedOpenAiRequestDefaults {
            grammar: Some(json!("root ::= \"default\"")),
            ..EmbeddedOpenAiRequestDefaults::default()
        };
        super::super::apply_chat_request_defaults(&mut request, &defaults).unwrap();
        let options = super::super::chat_template_options(&request, &defaults).unwrap();
        assert!(options.grammar.is_none());
        assert!(options.json_schema.is_none());
    }

    #[test]
    fn responses_nullable_strict_reaches_native_options() {
        let mut body = json!({"model":"test", "input":"hi", "text":{"format":{
            "type":"json_schema", "name":"answer", "strict":null,
            "schema":{"type":"integer","const":7}
        }}});
        skippy_inference_api::responses::normalize_openai_compat_request(
            "/v1/responses",
            &mut body,
        )
        .unwrap();
        let request: GenerationRequest = serde_json::from_value::<ChatCompletionRequest>(body)
            .unwrap()
            .into();
        assert!(resolve(&request).unwrap().1.is_some());
    }

    #[test]
    fn responses_omitted_schema_and_name_reach_unconstrained_native_json() {
        for format in [
            json!({"type":"json_schema"}),
            json!({"type":"json_schema","schema":{}}),
            json!({"type":"json_schema","schema":{"title":"Any JSON","description":"Any root"}}),
        ] {
            let mut body = json!({"model":"test","input":"hi","text":{"format":format}});
            skippy_inference_api::responses::normalize_openai_compat_request(
                "/v1/responses",
                &mut body,
            )
            .unwrap();
            let request: GenerationRequest = serde_json::from_value::<ChatCompletionRequest>(body)
                .unwrap()
                .into();
            let schema: Value =
                serde_json::from_str(&resolve(&request).unwrap().1.unwrap()).unwrap();
            assert_eq!(
                schema["type"],
                json!(["object", "array", "string", "number", "boolean", "null"])
            );
        }
    }

    #[test]
    fn preserves_legacy_and_bounds_standard_schema() {
        let legacy =
            request(json!({"json_schema":{"type":"object"}, "response_format":{"type":"text"}}));
        assert!(resolve(&legacy).unwrap().1.is_some());
        let oversized = request(
            json!({"response_format":{"type":"json_schema", "json_schema":{
                "name":"x", "schema":{"description":"x".repeat(MAX_NATIVE_PARSER_INPUT_BYTES)}
            }}}),
        );
        assert_eq!(
            resolve(&oversized)
                .unwrap_err()
                .body()
                .error
                .param
                .as_deref(),
            Some("response_format")
        );
    }
}
