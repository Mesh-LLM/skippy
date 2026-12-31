//! When the build script prepares the llama.cpp checkout itself.

#[allow(dead_code)]
#[path = "../build/native_link.rs"]
mod native_link;

#[test]
fn checkout_is_prepared_only_when_this_script_must_do_it() {
    assert!(native_link::needs_patched_source(
        "aarch64-apple-darwin",
        true,
        true,
        false
    ));
    for (target, prepare_exists, auto_build, pin_recorded) in [
        ("x86_64-pc-windows-msvc", true, true, false),
        ("aarch64-apple-darwin", false, true, false),
        ("aarch64-apple-darwin", true, false, false),
        ("aarch64-apple-darwin", true, true, true),
    ] {
        assert!(!native_link::needs_patched_source(
            target,
            prepare_exists,
            auto_build,
            pin_recorded
        ));
    }
}
