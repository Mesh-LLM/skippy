//! Typed v3 wire records and independent checked layout arithmetic.

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

const MAX_RECORDS: usize = 65_536;
const MAX_PARTS: usize = 131_072;
#[path = "ninfer/object.rs"]
mod object;
pub use object::Object;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Directory {
    pub components: BTreeMap<String, Value>,
    pub objects: Vec<Object>,
    pub bindings: BTreeMap<String, Binding>,
    pub uses: Vec<Use>,
    pub files: Vec<FileRecord>,
    #[serde(default = "empty_object")]
    pub metadata: Value,
    #[serde(default = "empty_object")]
    pub provenance: Value,
}

/// A tensor binding, never a resource reference. Parts are concatenated in
/// declaration order. A part's half-open range counts logical elements, not
/// encoded bytes (in particular not padded K or compressed code-plane bytes).
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(untagged, deny_unknown_fields)]
pub enum Binding {
    Object { object: String },
    Parts { parts: Vec<Part> },
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Part {
    pub object: String,
    pub range: [u64; 2],
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Use {
    pub parameter: String,
    pub input: String,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present_policy"
    )]
    pub activation_policy: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub auxiliaries: BTreeMap<String, Binding>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FileRecord {
    // A deserialize hook makes an absent `path` an error, while allowing null.
    #[serde(deserialize_with = "required_path")]
    pub path: Option<String>,
    pub payload_bytes: u64,
}

fn required_path<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<Option<String>, D::Error> {
    Option::<String>::deserialize(d)
}

fn present_policy<'de, D: Deserializer<'de>>(
    d: D,
) -> std::result::Result<Option<String>, D::Error> {
    String::deserialize(d).map(Some)
}

fn empty_object() -> Value {
    Value::Object(serde_json::Map::new())
}

pub(super) fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b).context("NInfer integer addition overflow")
}
fn multiply(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b)
        .context("NInfer integer multiplication overflow")
}
pub(super) fn align(value: u64, alignment: u64) -> Result<u64> {
    let remainder = value % alignment;
    if remainder == 0 {
        Ok(value)
    } else {
        add(value, alignment - remainder)
    }
}

fn identifier(value: &str) -> Result<()> {
    ensure!(
        !value.is_empty() && !value.contains('\0'),
        "NInfer identifier must be nonempty without NUL"
    );
    Ok(())
}

type ObjectIndex<'a> = BTreeMap<&'a str, &'a Object>;

impl Directory {
    pub(super) fn validate(&self) -> Result<()> {
        ensure!(
            self.files.len() == 1,
            "only single-file NInfer v3 artifacts are supported; linked files are never opened"
        );
        ensure!(
            self.files[0].path.is_none(),
            "NInfer entry file path must be null; external paths are not accepted"
        );
        let payload = self.files[0].payload_bytes;
        ensure!(payload > 0, "NInfer payload must not be empty");
        ensure!(
            !self.objects.is_empty() && self.objects.len() <= MAX_RECORDS,
            "invalid NInfer object count"
        );
        ensure!(
            self.bindings.len() <= MAX_RECORDS && self.uses.len() <= MAX_RECORDS,
            "NInfer binding/use count exceeds limit"
        );
        let mut index = BTreeMap::new();
        let mut previous_end = 0;
        for object in &self.objects {
            object
                .validate()
                .with_context(|| format!("object {}", object.id))?;
            ensure!(
                index.insert(object.id.as_str(), object).is_none(),
                "duplicate NInfer object id {}",
                object.id
            );
            let end = add(object.offset, object.bytes)?;
            ensure!(
                object.offset >= previous_end && end <= payload,
                "NInfer object ranges overlap, are unordered, or exceed payload"
            );
            previous_end = end;
        }
        self.validate_components(&index)?;
        self.validate_bindings(&index)?;
        ensure!(
            self.metadata.is_object() && self.provenance.is_object(),
            "NInfer metadata/provenance must be objects"
        );
        if let Some(name) = self.metadata.get("name") {
            identifier(name.as_str().context("metadata.name must be a string")?)?;
        }
        Ok(())
    }

    fn validate_bindings(&self, index: &ObjectIndex<'_>) -> Result<()> {
        let mut total_parts = 0;
        for (name, binding) in &self.bindings {
            identifier(name)?;
            total_parts += binding
                .validate(index)
                .with_context(|| format!("binding {name}"))?;
            ensure!(
                total_parts <= MAX_PARTS,
                "NInfer total binding parts exceed limit"
            );
        }
        let mut uses = BTreeSet::new();
        for usage in &self.uses {
            identifier(&usage.parameter)?;
            identifier(&usage.input)?;
            ensure!(
                self.bindings.contains_key(&usage.parameter),
                "NInfer Use references a missing parameter"
            );
            ensure!(
                uses.insert((&usage.parameter, &usage.input)),
                "duplicate NInfer parameter/input Use"
            );
            if let Some(policy) = &usage.activation_policy {
                ensure!(
                    matches!(policy.as_str(), "A16Only" | "AllowA8" | "AllowA4"),
                    "unsupported NInfer activation policy"
                );
            }
            ensure!(
                usage.auxiliaries.len() <= MAX_RECORDS,
                "too many NInfer auxiliaries"
            );
            for (role, binding) in &usage.auxiliaries {
                identifier(role)?;
                total_parts += binding
                    .validate(index)
                    .with_context(|| format!("auxiliary {role}"))?;
                ensure!(
                    total_parts <= MAX_PARTS,
                    "NInfer total binding parts exceed limit"
                );
            }
        }
        Ok(())
    }

    fn validate_components(&self, index: &ObjectIndex<'_>) -> Result<()> {
        ensure!(
            self.components.contains_key("text") && self.components.len() <= MAX_RECORDS,
            "NInfer components must contain text and be bounded"
        );
        for (name, component) in &self.components {
            identifier(name)?;
            members(component, &["config"], &["target", "resources", "proposal"])?;
            ensure!(
                component["config"].is_object(),
                "NInfer component config must be an object"
            );
            if let Some(target) = component.get("target") {
                let target = target
                    .as_str()
                    .context("component target must be a string")?;
                identifier(target)?;
                ensure!(
                    self.components.contains_key(target),
                    "dangling NInfer component target"
                );
            }
            if let Some(resources) = component.get("resources") {
                for (role, id) in resources
                    .as_object()
                    .context("component resources must be an object")?
                {
                    identifier(role)?;
                    let id = id.as_str().context("resource reference must be a string")?;
                    identifier(id)?;
                    ensure!(
                        index
                            .get(id)
                            .is_some_and(|object| object.kind == "resource"),
                        "dangling or non-resource NInfer component resource"
                    );
                }
            }
            if let Some(proposal) = component.get("proposal") {
                ensure!(name == "text", "only text may declare a NInfer proposal");
                validate_proposal(proposal)?;
            }
        }
        Ok(())
    }
}

fn members(value: &Value, required: &[&str], optional: &[&str]) -> Result<()> {
    let object = value
        .as_object()
        .context("NInfer record must be an object")?;
    ensure!(
        required.iter().all(|key| object.contains_key(*key)),
        "missing NInfer record field"
    );
    ensure!(
        object
            .keys()
            .all(|key| required.contains(&key.as_str()) || optional.contains(&key.as_str())),
        "unknown NInfer record field"
    );
    Ok(())
}

fn validate_proposal(value: &Value) -> Result<()> {
    members(value, &["domain"], &["rows"])?;
    match value["domain"].as_str() {
        Some("full") => ensure!(value.get("rows").is_none(), "full proposal must omit rows"),
        Some("indexed") => ensure!(
            value
                .get("rows")
                .and_then(Value::as_u64)
                .is_some_and(|n| n > 0),
            "indexed proposal needs positive integer rows"
        ),
        _ => bail!("invalid NInfer proposal domain"),
    }
    Ok(())
}

impl Binding {
    fn validate(&self, index: &ObjectIndex<'_>) -> Result<usize> {
        match self {
            Self::Object { object } => {
                tensor(index, object)?;
                Ok(1)
            }
            Self::Parts { parts } => validate_parts(parts, index),
        }
    }
}

fn tensor<'a>(index: &ObjectIndex<'a>, id: &str) -> Result<&'a Object> {
    identifier(id)?;
    let object = index.get(id).context("dangling NInfer tensor binding")?;
    ensure!(
        object.kind == "tensor",
        "NInfer binding must reference a tensor, not a resource"
    );
    Ok(object)
}

fn validate_parts(parts: &[Part], index: &ObjectIndex<'_>) -> Result<usize> {
    ensure!(
        !parts.is_empty() && parts.len() <= MAX_PARTS,
        "invalid NInfer multipart count"
    );
    let mut total = 0;
    let mut intervals = Vec::with_capacity(parts.len());
    for part in parts {
        let object = tensor(index, &part.object)?;
        let [start, end] = part.range;
        ensure!(
            start < end && end <= object.logical_elements()?,
            "NInfer binding range exceeds logical elements or is empty"
        );
        total = add(total, end - start)?;
        intervals.push((part.object.as_str(), start, end));
    }
    // Aliases in DISTINCT bindings/Uses are legitimate (e.g. fused parent row
    // views). Within one concatenation, overlapping source ranges are refused.
    intervals.sort_unstable();
    for pair in intervals.windows(2) {
        ensure!(
            pair[0].0 != pair[1].0 || pair[0].2 <= pair[1].1,
            "overlapping NInfer multipart ranges"
        );
    }
    Ok(parts.len())
}
