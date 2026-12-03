use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;

use crate::{Error, Fingerprint, Gguf, ModelLayout, Value};

impl ModelLayout {
    /// Reads the layout of the model at `path`, following split files.
    ///
    /// For a split model, `path` must be the first file, `*-00001-of-0000N.gguf`.
    pub fn open(path: &Path) -> Result<Self, Error> {
        let maps = map_model(path)?;
        let slices: Vec<&[u8]> = maps.iter().map(|m| &m[..]).collect();
        Self::from_bytes(&slices)
    }

    /// Reads the layout from the bytes of each file, split 0 first.
    pub fn from_bytes(files: &[&[u8]]) -> Result<Self, Error> {
        let parsed = files
            .iter()
            .map(|b| Gguf::parse(b))
            .collect::<Result<Vec<_>, _>>()?;
        let mut hasher = blake3::Hasher::new();
        for (bytes, gguf) in files.iter().zip(&parsed) {
            hasher.update(&bytes[..to_usize(gguf.header_len)]);
        }
        let lens: Vec<u64> = files.iter().map(|b| b.len() as u64).collect();
        Self::from_parsed(&parsed, &lens, Fingerprint(*hasher.finalize().as_bytes()))
    }
}

/// Hashes every byte of the model at `path`, all split files in order.
pub fn full_hash(path: &Path) -> Result<Fingerprint, Error> {
    let mut hasher = blake3::Hasher::new();
    // shortcut: single-threaded hashing; switch to update_rayon if a large model takes too long.
    for map in map_model(path)? {
        hasher.update(&map);
    }
    Ok(Fingerprint(*hasher.finalize().as_bytes()))
}

/// Memory-maps the model at `path` and its split siblings, split 0 first.
pub fn map_model(path: &Path) -> Result<Vec<Mmap>, Error> {
    let first = map(path)?;
    let gguf = Gguf::parse(&first)?;
    let split = |key: &str| gguf.get(key).and_then(Value::as_u64);
    let count = split("split.count").unwrap_or(1);
    if count <= 1 {
        return Ok(vec![first]);
    }
    if count > u64::from(u16::MAX) {
        return Err(split_error(path, "split.count is larger than 65535"));
    }
    if split("split.no") != Some(0) {
        return Err(split_error(
            path,
            "this is not the first split; pass the *-00001-of-*.gguf file",
        ));
    }
    // The layout checks that each sibling carries its own split number.
    let mut maps = vec![first];
    for sibling in &split_paths(path, count)?[1..] {
        maps.push(map(sibling)?);
    }
    Ok(maps)
}

/// `dir/prefix-00001-of-00003.gguf` to the paths of all three splits.
fn split_paths(first: &Path, count: u64) -> Result<Vec<PathBuf>, Error> {
    let name = first.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let suffix = format!("-00001-of-{count:05}.gguf");
    let prefix = name.strip_suffix(&suffix).ok_or_else(|| {
        split_error(
            first,
            &format!("metadata announces {count} splits, but the name does not end in {suffix}"),
        )
    })?;
    Ok((1..=count)
        .map(|no| first.with_file_name(format!("{prefix}-{no:05}-of-{count:05}.gguf")))
        .collect())
}

fn map(path: &Path) -> Result<Mmap, Error> {
    let io = |source| Error::Io {
        path: path.to_owned(),
        source,
    };
    let file = File::open(path).map_err(io)?;
    // SAFETY: the map is only read. Another process truncating or rewriting the
    // file while it is mapped can fault the reader; model files are treated as
    // immutable, as llama.cpp does.
    unsafe { Mmap::map(&file) }.map_err(io)
}

fn split_error(path: &Path, reason: &str) -> Error {
    Error::Split {
        path: path.to_owned(),
        reason: reason.to_owned(),
    }
}

fn to_usize(n: u64) -> usize {
    usize::try_from(n).expect("header length came from a slice length")
}
