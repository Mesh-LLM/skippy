use super::{MODEL_ID, WEIGHTS_ID};
use minijinja::{Environment, context};
use sha2::{Digest, Sha256};
use skippy_inference_api::{
    InferenceError, InferenceResult,
    generation::{GenerationMessage, MessageContent},
};
use skippy_tokenizer::{
    EncodeRequest, EncodeResponse, InputPiece, MAX_TOKENIZE_PIECES, SpecialTokenPolicy,
    TokenizeBatchItem, TokenizeRequest, TokenizeResponse, Tokenizer, TokenizerError,
    TokenizerIdentity,
};
use tokenizers::Tokenizer as HfTokenizer;

pub(super) struct BundleTokenizer {
    pub hf: HfTokenizer,
    pub eos: Vec<u32>,
    pub template_sha256: String,
    identity: TokenizerIdentity,
    template: Environment<'static>,
}

impl BundleTokenizer {
    pub(super) fn new(bytes: &[u8], template: String, eos: Vec<u32>) -> anyhow::Result<Self> {
        let mut hf = HfTokenizer::from_bytes(bytes).map_err(anyhow::Error::msg)?;
        hf.with_truncation(None).map_err(anyhow::Error::msg)?;
        hf.with_padding(None);
        anyhow::ensure!(
            !eos.is_empty() && eos.iter().all(|&id| hf.id_to_token(id).is_some()),
            "NInfer EOS IDs are missing from the bundle tokenizer"
        );
        let mut environment = Environment::new();
        environment.set_fuel(Some(1_000_000));
        environment
            .set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        environment.add_function(
            "raise_exception",
            |message: String| -> Result<(), minijinja::Error> {
                Err(minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    message,
                ))
            },
        );
        let template_sha256 = hex::encode(Sha256::digest(template.as_bytes()));
        environment.add_template_owned("native", template)?;
        Ok(Self {
            hf,
            eos,
            template_sha256,
            identity: TokenizerIdentity {
                model_id: MODEL_ID.into(),
                source_model_sha256: WEIGHTS_ID.trim_start_matches("sha256:").into(),
                tokenizer_id: format!("sha256:{}", hex::encode(Sha256::digest(bytes))),
                tokenizer_version: Some("ninfer-hf-json-v1".into()),
                stage_index: 0,
                serving_profile: Some("ninfer".into()),
            },
            template: environment,
        })
    }

    pub(super) fn render(&self, messages: &[GenerationMessage]) -> InferenceResult<String> {
        let mut bytes = 0usize;
        for message in messages {
            if !matches!(
                message.role.as_str(),
                "system" | "developer" | "user" | "assistant"
            ) || !message.extra.is_empty()
            {
                return Err(InferenceError::unsupported(
                    "NInfer supports plain text chat roles only",
                ));
            }
            match &message.content {
                Some(MessageContent::Text(text)) => bytes = bytes.saturating_add(text.len()),
                Some(MessageContent::Parts(parts)) => {
                    for part in parts {
                        let Some(text) = &part.text else {
                            return Err(InferenceError::unsupported(
                                "NInfer requires text content",
                            ));
                        };
                        if part.content_type != "text" || !part.extra.is_empty() {
                            return Err(InferenceError::unsupported(
                                "NInfer supports text content only",
                            ));
                        }
                        bytes = bytes.saturating_add(text.len());
                    }
                }
                None | Some(MessageContent::Other(_)) => {
                    return Err(InferenceError::unsupported("NInfer requires text content"));
                }
            }
        }
        if bytes > self.limits().max_input_bytes {
            return Err(InferenceError::context_length_exceeded(
                "NInfer chat input exceeds the tokenizer byte limit",
            ));
        }
        self.template
            .get_template("native")
            .and_then(|template| {
                template.render(context!(
                    messages,
                    add_generation_prompt => true,
                    enable_thinking => false,
                ))
            })
            .map_err(|error| {
                InferenceError::invalid_request(format!("NInfer chat template: {error}"))
            })
    }

    pub(super) fn text_ids(&self, text: String) -> InferenceResult<Vec<u32>> {
        let response = self
            .encode(EncodeRequest::bytes(
                self.identity.clone(),
                text.into_bytes(),
            ))
            .map_err(|error| match error {
                // Both limits lie far above the longest prompt that the engine reads.
                TokenizerError::TooManyTokens { .. } | TokenizerError::InputTooLarge { .. } => {
                    InferenceError::context_length_exceeded(error.to_string())
                }
                _ => InferenceError::invalid_request(error.to_string()),
            })?;
        response
            .token_ids
            .into_iter()
            .map(|id| {
                u32::try_from(id)
                    .map_err(|_| InferenceError::internal("negative bundle tokenizer ID"))
            })
            .collect()
    }

    fn check_identity(&self, expected: TokenizerIdentity) -> Result<(), TokenizerError> {
        if expected != self.identity {
            return Err(TokenizerError::IdentityMismatch {
                expected: Box::new(expected),
                actual: Box::new(self.identity.clone()),
            });
        }
        Ok(())
    }

    fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<i32>, TokenizerError> {
        let limits = self.limits();
        if text.len() > limits.max_input_bytes {
            return Err(TokenizerError::InputTooLarge {
                limit: limits.max_input_bytes,
            });
        }
        let encoding =
            self.hf
                .encode(text, add_special)
                .map_err(|error| TokenizerError::BackendFailure {
                    message: error.to_string(),
                })?;
        if encoding.len() > limits.max_output_tokens {
            return Err(TokenizerError::TooManyTokens {
                limit: limits.max_output_tokens,
            });
        }
        encoding
            .get_ids()
            .iter()
            .map(|&id| {
                i32::try_from(id).map_err(|error| TokenizerError::BackendFailure {
                    message: error.to_string(),
                })
            })
            .collect()
    }
}

impl Tokenizer for BundleTokenizer {
    fn identity(&self) -> &TokenizerIdentity {
        &self.identity
    }

    fn tokenize_batch(
        &self,
        requests: &[TokenizeRequest],
    ) -> Result<Vec<TokenizeBatchItem>, TokenizerError> {
        let limits = self.limits();
        if requests.len() > limits.max_batch_size {
            return Err(TokenizerError::BatchTooLarge {
                limit: limits.max_batch_size,
            });
        }
        let total = requests.iter().fold(0usize, |bytes, request| {
            bytes.saturating_add(request.text.len())
        });
        if total > limits.max_batch_input_bytes {
            return Err(TokenizerError::BatchInputTooLarge {
                limit: limits.max_batch_input_bytes,
            });
        }
        Ok(requests
            .iter()
            .enumerate()
            .map(|(request_index, request)| {
                let result = (|| {
                    self.check_identity(request.expected_identity.clone())?;
                    if request.include_token_pieces {
                        return Err(unsupported("token pieces are unavailable"));
                    }
                    Ok(TokenizeResponse {
                        identity: self.identity.clone(),
                        token_ids: self.tokenize(
                            &request.text,
                            request.special_tokens == SpecialTokenPolicy::Add,
                        )?,
                        token_pieces: None,
                    })
                })();
                TokenizeBatchItem {
                    request_index,
                    result,
                }
            })
            .collect())
    }

    fn encode(&self, request: EncodeRequest) -> Result<EncodeResponse, TokenizerError> {
        let limit = self.limits().max_input_bytes;
        let len = request
            .total_input_bytes()
            .filter(|&len| len <= limit)
            .ok_or(TokenizerError::InputTooLarge { limit })?;
        if request.pieces.len() > MAX_TOKENIZE_PIECES {
            return Err(TokenizerError::TooManyPieces {
                limit: MAX_TOKENIZE_PIECES,
            });
        }
        self.check_identity(request.expected_identity)?;
        let mut bytes = Vec::with_capacity(len);
        for piece in request.pieces {
            match piece {
                InputPiece::Bytes(piece) => bytes.extend(piece),
                InputPiece::Control { .. } => {
                    return Err(unsupported("opaque controls are unavailable"));
                }
            }
        }
        let text = std::str::from_utf8(&bytes).map_err(|_| unsupported("invalid UTF-8"))?;
        Ok(EncodeResponse {
            identity: self.identity.clone(),
            token_ids: self.tokenize(text, false)?,
        })
    }
}

fn unsupported(reason: &str) -> TokenizerError {
    TokenizerError::UnsupportedInput {
        reason: reason.into(),
    }
}
