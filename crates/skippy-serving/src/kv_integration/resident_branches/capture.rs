//! Inherit only complete windows from a proven ancestor. Equal input tokens
//! alone are insufficient because different forward shapes can round differently.
use super::super::config::{kv_page_geometry, kv_range_descriptor};
use super::*;
use skippy_runtime::{KvPageComponentRole as Role, RuntimeKvPageDesc as Page};

pub(super) enum Capture {
    Whole,
    Suffix {
        base: Box<Page>,
        sliding: Option<Box<Page>>,
    },
}

impl Capture {
    pub fn plan(branch: &FrozenBranch, desc: &Page) -> (Self, Option<BranchImage>) {
        let Some(parent) = branch.0.parent.image() else {
            return (Self::Whole, None);
        };
        let tokens = parent.tokens();
        if desc.token_count as usize == branch.0.tokens.len()
            && tokens.len() < branch.0.tokens.len()
            && branch.0.tokens.starts_with(&tokens)
            && let Some(old) = parent.base()
            && old.token_count as usize == tokens.len()
            && let Some(plan) = Self::extension(old, desc)
        {
            return (plan, Some(parent));
        }
        (Self::Whole, None)
    }

    fn extension(old: &Page, desc: &Page) -> Option<Self> {
        old.validate_payload(old.payload_bytes.try_into().ok()?)
            .ok()?;
        desc.validate_payload(desc.payload_bytes.try_into().ok()?)
            .ok()?;
        let (base, prior, sliding, geometry) = if let Some([base, _]) = storage::components(desc) {
            (
                desc.component_page(Role::Base)?,
                old.component_page(Role::Base)?,
                Some(Box::new(desc.component_page(Role::Swa)?)),
                base,
            )
        } else {
            (
                desc.clone(),
                old.clone(),
                None,
                kv_page_geometry(desc, desc.payload_bytes)?,
            )
        };
        let from = prior.token_count / geometry.window_rows * geometry.window_rows;
        if from == 0
            || prior.token_start != 0
            || base.token_start != 0
            || geometry.tail_bytes != 0
            || prior.token_count >= base.token_count
        {
            return None;
        }
        let mut expected = base.clone();
        expected.token_count = prior.token_count;
        expected.payload_bytes = geometry.bytes_per_row().checked_mul(prior.token_count)?;
        if prior != expected {
            return None;
        }
        Some(Self::Suffix {
            base: Box::new(kv_range_descriptor(&base, from)?),
            sliding,
        })
    }

    pub fn bytes(&self, desc: &Page) -> Result<usize> {
        let n = match self {
            Self::Whole => desc.payload_bytes,
            Self::Suffix { base, sliding } => base
                .payload_bytes
                .checked_add(sliding.as_ref().map_or(0, |s| s.payload_bytes))
                .context("capture overflow")?,
        };
        Ok(usize::try_from(n)?)
    }

    pub fn read(
        self,
        rt: &mut RuntimeState,
        sequence: i32,
        desc: &Page,
        mut destination: Vec<u8>,
    ) -> Result<(Vec<u8>, Option<u64>)> {
        let Self::Suffix { base, sliding } = self else {
            let page = rt.export_branch_page(SESSION, sequence, desc.token_count, destination)?;
            ensure!(&page.desc == desc, "branch page changed during capture");
            return Ok((page.payload, None));
        };
        let (prefix, tail) = destination
            .split_at_mut_checked(usize::try_from(base.payload_bytes)?)
            .context("short branch capture buffer")?;
        read_part(
            rt,
            sequence,
            &base,
            prefix,
            sliding.as_ref().map(|_| Role::Base),
        )?;
        if let Some(swa) = sliding {
            read_part(rt, sequence, &swa, tail, Some(Role::Swa))?;
        }
        Ok((destination, Some(base.token_start)))
    }
}

fn read_part(
    rt: &mut RuntimeState,
    sequence: i32,
    desc: &Page,
    destination: &mut [u8],
    role: Option<Role>,
) -> Result<()> {
    let end = desc
        .token_start
        .checked_add(desc.token_count)
        .context("capture range overflow")?;
    let part =
        rt.export_branch_range(SESSION, sequence, desc.token_start..end, destination, role)?;
    ensure!(
        &part == desc && destination.len() as u64 == desc.payload_bytes,
        "branch component changed during capture"
    );
    Ok(())
}
