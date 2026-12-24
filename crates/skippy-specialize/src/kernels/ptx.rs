//! Checks of the PTX image that need no driver, and the launch bounds it is assembled with.
use super::entry::{Entry, bound};
use anyhow::{Context, Result, ensure};
use std::ffi::CString;

/// Bound every entry of the engine's image and check it against the entry table.
pub(super) fn prepare(raw: &str) -> Result<CString> {
    ensure!(
        raw.lines().any(|line| line.trim() == ".target sm_120a"),
        "PTX must target sm_120a"
    );
    let mut ptx = raw.to_owned();
    for &entry in Entry::ALL {
        bound(&mut ptx, entry)?;
        let (_, declaration) = ptx
            .split_once(&format!(".entry {}(", entry.name()))
            .with_context(|| format!("missing PTX entry {}", entry.name()))?;
        check(entry, declaration)?;
    }
    CString::new(ptx).context("PTX contains an interior NUL byte")
}

/// `declaration` starts at the entry's parameters.
fn check(entry: Entry, declaration: &str) -> Result<()> {
    let (parameters, body) = declaration
        .split_once(')')
        .context("unterminated PTX entry")?;
    let sizes = parameters
        .split(',')
        .map(|parameter| match parameter.split_whitespace().nth(1) {
            Some(".u64") => 8,
            Some(".u32" | ".f32") => 4,
            _ => 0,
        });
    ensure!(
        sizes.eq(entry.parameter_sizes()),
        "unexpected PTX parameters of {}",
        entry.name()
    );
    let (body, _) = body
        .split_once("\n}")
        .with_context(|| format!("unterminated PTX body of {}", entry.name()))?;
    let local = body.split_whitespace().any(|word| {
        word == ".local" || word.starts_with("ld.local") || word.starts_with("st.local")
    });
    ensure!(
        !local || uses_local_memory(entry),
        "{} uses PTX local memory",
        entry.name()
    );
    Ok(())
}

/// The entries that index small arrays, which PTX can only do in local memory.
const fn uses_local_memory(entry: Entry) -> bool {
    matches!(entry, Entry::Fp8Native | Entry::Q8FcC8 | Entry::Q4Head)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn declaration(entry: Entry) -> String {
        let parameters: Vec<_> = entry
            .parameter_sizes()
            .enumerate()
            .map(|(index, bytes)| format!(".param .u{} p{index}", bytes * 8))
            .collect();
        format!(
            ".visible .entry {}({})\n{{\n\tret;\n}}\n",
            entry.name(),
            parameters.join(", ")
        )
    }

    fn image() -> String {
        let entries: String = Entry::ALL.iter().map(|&entry| declaration(entry)).collect();
        format!(".version 8.6\n.target sm_120a\n.address_size 64\n{entries}")
    }

    /// The image with the declaration of `entry` replaced by `edit` of it.
    fn edited(entry: Entry, edit: impl FnOnce(&str) -> String) -> String {
        let original = declaration(entry);
        image().replace(&original, &edit(&original))
    }

    fn rejected(image: &str, reason: &str) {
        let error = prepare(image).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
    }

    #[test]
    fn every_entry_gets_its_launch_bounds_once() {
        let prepared = prepare(&image()).unwrap().into_string().unwrap();
        for &entry in Entry::ALL {
            let [x, y, z] = entry.block();
            let (_, rest) = prepared
                .split_once(&format!(".entry {}(", entry.name()))
                .unwrap();
            let (header, _) = rest.split_once('{').unwrap();
            assert!(
                header.contains(&format!(".maxntid {x}, {y}, {z}\n")),
                "{header}"
            );
            assert_eq!(
                header.contains(".minnctapersm 1"),
                entry == Entry::Nvfp4GateUpProductTable
            );
        }
        let again = prepare(&prepared).unwrap().into_string().unwrap();
        assert_eq!(again, prepared);
    }

    #[test]
    fn missing_duplicate_commented_and_conflicting_entries_are_rejected() {
        let entry = Entry::KvAppend;
        for (edit, reason) in [
            (|_: &str| String::new()) as fn(&str) -> String,
            |entry| format!("{entry}{entry}"),
            |entry| entry.replace(".visible", "// .visible"),
            |entry| entry.replace(")\n", ")\n.maxntid 32, 1, 1\n"),
        ]
        .into_iter()
        .zip([
            "missing",
            "duplicate",
            "missing",
            "unexpected launch bounds",
        ]) {
            rejected(&edited(entry, edit), reason);
        }
    }

    #[test]
    fn parameters_must_match_the_entry_table() {
        for edit in [
            (|entry: &str| entry.replace(".u32 p4", ".u64 p4")) as fn(&str) -> String,
            |entry| entry.replace(".u64 p0", ".u32 p0"),
            |entry| entry.replace(", .param .u32 p8", ""),
        ] {
            rejected(&edited(Entry::KvAppend, edit), "unexpected PTX parameters");
        }
    }

    #[test]
    fn local_memory_is_allowed_only_where_arrays_are_indexed() {
        let spill = |entry: &str| entry.replace("\tret;", "\t.local .align 4 .b8 a[16];\n\tret;");
        rejected(&edited(Entry::Embed, spill), "local memory");
        for entry in [Entry::Fp8Native, Entry::Q8FcC8, Entry::Q4Head] {
            prepare(&edited(entry, spill)).unwrap();
        }
    }

    #[test]
    fn another_target_and_an_interior_nul_are_rejected() {
        rejected(&image().replace("sm_120a", "sm_120"), "sm_120a");
        rejected(&format!("{}\0", image()), "NUL");
    }
}
