use anyhow::{Result, ensure};

pub(in crate::frontend) fn parse_type(value: &str) -> Result<u32> {
    ensure!(
        !value.trim().eq_ignore_ascii_case("turbo4"),
        "Turbo4 is supported only for the live value cache"
    );
    skippy_runtime::parse_cache_type(value)
}

#[cfg(test)]
mod tests {
    use super::parse_type;

    #[test]
    fn draft_cache_keeps_the_preexisting_formats() {
        for value in ["", "f16", "q8", "q8_0", "q4", "q4_0"] {
            assert_eq!(
                parse_type(value).unwrap(),
                skippy_runtime::parse_cache_type(value).unwrap()
            );
        }
        assert!(parse_type(" Turbo4 ").is_err());
    }
}
