use anyhow::{Context, Result};
use reqwest::blocking::Client;
use serde::Deserialize;

use super::console;

pub(super) fn selection(input: &str) -> Option<&str> {
    let arg = input.strip_prefix(":model")?;
    (arg.is_empty() || arg.starts_with(char::is_whitespace)).then(|| arg.trim())
}

pub(super) fn select(
    client: &Client,
    endpoint: &str,
    selected: &mut String,
    target: &str,
) -> Result<()> {
    let models = match list(client, endpoint) {
        Ok(models) => models,
        Err(error) => {
            console::write_status(&format!("Could not list models. {error:#}"))?;
            return Ok(());
        }
    };
    if target.is_empty() {
        for model in models {
            let marker = if model.id == *selected { "*" } else { " " };
            console::write_line(&format!("  {marker} {}", model.id))?;
        }
    } else if models.into_iter().any(|model| model.id == target) {
        *selected = target.to_owned();
        console::write_status(&format!("Using {selected}."))?;
    } else {
        console::write_status(&format!(
            "No served model named {target:?}. Type :model to list models."
        ))?;
    }
    Ok(())
}

pub(super) fn first(client: &Client, endpoint: &str) -> Result<String> {
    list(client, endpoint)?
        .into_iter()
        .next()
        .map(|model| model.id)
        .context("/models returned no model ID; pass --model")
}

fn list(client: &Client, endpoint: &str) -> Result<Vec<Model>> {
    let response = client
        .get(format!("{endpoint}/models"))
        .send()
        .context("list models")?
        .error_for_status()
        .context("list models")?;
    let body: ModelList = response.json().context("parse model list")?;
    Ok(body.data)
}

#[derive(Deserialize)]
struct ModelList {
    data: Vec<Model>,
}

#[derive(Deserialize)]
struct Model {
    id: String,
}

#[cfg(test)]
mod tests {
    use super::selection;

    #[test]
    fn model_command_preserves_exact_model_ids() {
        assert_eq!(selection(":model"), Some(""));
        assert_eq!(
            selection(":model\tQwen/Qwen3-0.6B-GGUF:Q8_0"),
            Some("Qwen/Qwen3-0.6B-GGUF:Q8_0")
        );
        assert_eq!(selection(":models"), None);
    }
}
