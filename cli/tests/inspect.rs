//! Tests for `hotset inspect` on a synthetic model, and for commands a build lacks.
//!
//! Set `HOTSET_BLESS=1` to rewrite the golden files after an intended change.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use hotset_synth::{Moe, TensorType};

fn model(dir: &Path) -> PathBuf {
    let path = dir.join("model.gguf");
    Moe {
        blocks: 4,
        dense_leading: 1,
        embd: 256,
        ff: 256,
        down: TensorType::Q6_K,
        shared_expert: true,
        ..Moe::default()
    }
    .gguf()
    .write(&path)
    .unwrap();
    path
}

fn scratch_dir(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("hotset-cli-{}-{test}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn hotset(args: &[&std::ffi::OsStr]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_hotset"))
        .args(args)
        .output()
        .unwrap()
}

fn assert_golden(name: &str, actual: &str) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden")
        .join(name);
    if std::env::var_os("HOTSET_BLESS").is_some() {
        fs::write(&path, actual).unwrap();
    }
    let expected = fs::read_to_string(&path).unwrap();
    assert_eq!(
        actual, expected,
        "golden file {name}; rerun with HOTSET_BLESS=1 if intended"
    );
}

#[test]
fn inspect_prints_layout_table() {
    let dir = scratch_dir("table");
    let out = hotset(&["inspect".as_ref(), model(&dir).as_os_str()]);

    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_golden("inspect.txt", &String::from_utf8(out.stdout).unwrap());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn inspect_json_includes_full_hash_on_request() {
    let dir = scratch_dir("json");
    let out = hotset(&[
        "inspect".as_ref(),
        model(&dir).as_os_str(),
        "--json".as_ref(),
        "--full-hash".as_ref(),
    ]);

    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_golden("inspect.json", &String::from_utf8(out.stdout).unwrap());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn inspect_names_the_file_it_cannot_read() {
    let out = hotset(&["inspect".as_ref(), "no-such-model.gguf".as_ref()]);

    assert!(!out.status.success());
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stderr.contains("no-such-model.gguf"), "{stderr}");
}

#[cfg(not(feature = "capture"))]
#[test]
fn capture_without_the_feature_names_the_build_that_has_it() {
    let out = hotset(&[
        "capture".as_ref(),
        "--model".as_ref(),
        "model.gguf".as_ref(),
    ]);

    assert!(!out.status.success());
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stderr.contains("--features capture"), "{stderr}");
}
