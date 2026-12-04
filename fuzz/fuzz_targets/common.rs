//! Fixed inputs the fuzz targets share.

#![allow(dead_code, reason = "each target uses a subset")]

use std::path::PathBuf;
use std::sync::LazyLock;

use hotset_model::ModelLayout;
use hotset_synth::Moe;

/// Blocks 0 and 1 dense, blocks 2 and 3 with 8 experts and top-2 routing.
pub static MODEL: LazyLock<ModelLayout> = LazyLock::new(|| {
    let gguf = Moe {
        blocks: 4,
        dense_leading: 2,
        ..Moe::default()
    }
    .gguf();
    ModelLayout::from_bytes(&[&gguf.to_bytes()]).expect("the synthetic model parses")
});

/// Scratch directory of this process; the parsers under test read paths only.
pub static DIR: LazyLock<PathBuf> = LazyLock::new(|| {
    let dir = std::env::temp_dir().join(format!("hotset-fuzz-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("creating the scratch directory");
    dir
});

/// Writes `bytes` to the file `name` in [`DIR`] and returns its path.
pub fn file(name: &str, bytes: &[u8]) -> PathBuf {
    let path = DIR.join(name);
    std::fs::write(&path, bytes).expect("writing a scratch file");
    path
}
