//! Anthropic-shaped model discovery for `GET /v1/models` and `GET /v1/models/{id}`.
//!
//! Anthropic clients always send `anthropic-version`; OpenAI clients never do.
//! The same routes therefore serve the Anthropic list shape (`type: "model"`,
//! `display_name`, RFC 3339 `created_at`, `has_more` cursor fields) only when
//! that header is present.

use axum::http::HeaderMap;
use serde_json::{Value, json};

use crate::models::ModelObject;

pub(crate) fn wants_anthropic_shape(headers: &HeaderMap) -> bool {
    headers.contains_key("anthropic-version")
}

pub(crate) fn model_value(model: &ModelObject) -> Value {
    json!({
        "type": "model",
        "id": model.id,
        "display_name": model.id,
        "created_at": rfc3339_utc(model.created),
    })
}

pub(crate) fn list_value(models: &[ModelObject]) -> Value {
    json!({
        "data": models.iter().map(model_value).collect::<Vec<_>>(),
        "has_more": false,
        "first_id": models.first().map(|model| model.id.as_str()),
        "last_id": models.last().map(|model| model.id.as_str()),
    })
}

/// Format Unix seconds as `YYYY-MM-DDTHH:MM:SSZ` (proleptic Gregorian, UTC).
fn rfc3339_utc(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rem / 3_600,
        rem % 3_600 / 60,
        rem % 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_unix_seconds_as_rfc3339() {
        assert_eq!(rfc3339_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(rfc3339_utc(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(rfc3339_utc(1_797_035_409), "2026-12-12T00:30:09Z");
    }
}
