use super::super::native_mtp_views::NativeMtpViews;
use super::HashWriter;
use crate::artifact::ninfer::{Binding, NinferArtifact};
use anyhow::{Context, Result, ensure};
use std::{
    collections::{BTreeMap, BTreeSet},
    io::{self, Write},
};

pub(super) struct VerifiedMtp {
    pub(super) views: NativeMtpViews,
    parents: BTreeMap<String, (u64, String)>,
}

impl VerifiedMtp {
    pub(super) fn resolve(source: &mut NinferArtifact) -> Result<Self> {
        let views = NativeMtpViews::resolve(source).context("validate native MTP tensor views")?;
        let mut parents = BTreeMap::new();
        for id in selected_parent_ids(&views, source.directory())? {
            let object = source
                .directory()
                .objects
                .iter()
                .find(|object| object.id == id)
                .with_context(|| format!("native MTP parent not found: {id}"))?;
            ensure!(object.kind == "tensor", "native MTP parent is not a tensor");
            let bytes = object.bytes;
            let digest = hash_parent(source, &id, bytes)?;
            parents.insert(id, (bytes, digest));
        }
        Ok(Self { views, parents })
    }

    pub(super) fn parents(&self) -> impl Iterator<Item = (&str, u64)> {
        self.parents
            .iter()
            .map(|(id, (bytes, _))| (id.as_str(), *bytes))
    }

    pub(super) fn copy_parent(
        &self,
        source: &mut NinferArtifact,
        object_id: &str,
        destination: &mut impl Write,
    ) -> Result<u64> {
        let (bytes, digest) = self
            .parents
            .get(object_id)
            .context("native MTP physical parent was not selected")?;
        let mut checked = HashWriter::new(destination);
        source.read_object_range(object_id, 0, *bytes, &mut checked)?;
        checked.finish(*bytes, Some(digest))?;
        Ok(*bytes)
    }
}

fn selected_parent_ids(
    views: &NativeMtpViews,
    directory: &crate::artifact::ninfer::Directory,
) -> Result<BTreeSet<String>> {
    let mut ids = BTreeSet::new();
    for view in [
        &views.fc,
        &views.query_gate,
        &views.key,
        &views.value,
        &views.attention_output,
        &views.mlp_gate,
        &views.mlp_up,
        &views.mlp_down,
    ] {
        ids.insert(view.object_id.clone());
    }
    ids.extend([
        views.norms.embedding.object_id.clone(),
        views.norms.hidden.object_id.clone(),
        views.norms.final_norm.object_id.clone(),
        views.norms.input.object_id.clone(),
        views.norms.post_attention.object_id.clone(),
        views.norms.query.object_id.clone(),
        views.norms.key.object_id.clone(),
    ]);
    ids.insert(views.proposal_head.object_id.clone());
    let proposal_map = directory
        .bindings
        .get("proposal/token_ids")
        .context("native proposal token-map binding is missing")?;
    match proposal_map {
        Binding::Object { object } => {
            ids.insert(object.clone());
        }
        Binding::Parts { .. } => anyhow::bail!("native proposal token map must bind one object"),
    }
    Ok(ids)
}

fn hash_parent(
    source: &mut crate::artifact::ninfer::NinferArtifact,
    object_id: &str,
    bytes: u64,
) -> Result<String> {
    let mut sink = io::sink();
    let mut checked = HashWriter::new(&mut sink);
    let copied = source.read_object_range(object_id, 0, bytes, &mut checked)?;
    ensure!(copied == bytes, "short native MTP parent read");
    checked.finish(bytes, None)
}
