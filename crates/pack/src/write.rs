use std::fs::{self, File};
use std::io::{self, BufWriter, Read as _, Seek as _, SeekFrom, Write as _};
use std::path::{Path, PathBuf};

use hotset_model::{ModelLayout, map_model};
use memmap2::Mmap;

use crate::format::{self, HEADER_LEN};
use crate::{Block, Error, Layer, Pack, Part, source};

/// Writes the pack for the model at `model` to `out` and returns its index.
///
/// Writes `<out>.tmp` first and renames it once header, index and footer are
/// in place, so `out` is either the old file or a complete pack. An existing
/// `out` is replaced only if it starts like a pack, so a mistyped path cannot
/// overwrite the model.
pub fn write(model: &Path, out: &Path, alignment: u32) -> Result<Pack, Error> {
    format::check_alignment(alignment)?;
    refuse_non_pack(out)?;
    let layout = ModelLayout::open(model)?;
    for l in &layout.moe_layers {
        if let Some(p) = l.parts.iter().find(|p| p.size_derived) {
            return Err(Error::UnknownSize {
                block: l.block,
                part: p.kind,
            });
        }
    }
    let maps = map_model(model)?;
    let mut pack = index(&layout, alignment);
    let data_offset = format::align_up(HEADER_LEN + format::index_len(&pack), alignment);
    let mut cursor = data_offset;
    for layer in &mut pack.layers {
        let len = layer.expert_bytes();
        for block in &mut layer.experts {
            block.offset = cursor;
            cursor = format::align_up(cursor + len, alignment);
        }
    }

    let mut tmp = out.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    let result = write_file(&tmp, &mut pack, &layout, &maps, data_offset)
        .and_then(|()| fs::rename(&tmp, out).map_err(|e| Error::io(out, e)));
    if result.is_err() {
        // Best effort: the error that matters is the one being returned.
        let _ = fs::remove_file(&tmp);
    }
    result.map(|()| pack)
}

fn refuse_non_pack(out: &Path) -> Result<(), Error> {
    let mut magic = [0; 6];
    match File::open(out).and_then(|mut f| f.read_exact(&mut magic)) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Ok(()) if &magic == b"HSPACK" => Ok(()),
        _ => Err(Error::NotAPack(out.to_owned())),
    }
}

/// The pack index for `layout` with zero offsets and hashes.
fn index(layout: &ModelLayout, alignment: u32) -> Pack {
    let classes: Vec<u64> = layout
        .size_classes()
        .iter()
        .map(|c| c.expert_bytes)
        .collect();
    let layers = layout
        .moe_layers
        .iter()
        .map(|l| {
            let mut offset = 0;
            let parts = l
                .parts
                .iter()
                .map(|p| {
                    let part = Part {
                        kind: p.kind,
                        dtype: p.dtype,
                        offset,
                        len: p.expert_stride,
                    };
                    offset += p.expert_stride;
                    part
                })
                .collect();
            let len = l.expert_bytes();
            let class = classes
                .iter()
                .position(|&c| c == len)
                .expect("size classes cover every layer");
            let block = Block {
                offset: 0,
                hash: [0; 32],
            };
            Layer {
                block: l.block,
                class: u32::try_from(class).expect("fewer classes than layers"),
                parts,
                experts: vec![block; l.n_experts as usize],
            }
        })
        .collect();
    Pack {
        alignment,
        fingerprint: layout.fingerprint,
        classes,
        layers,
    }
}

fn write_file(
    tmp: &Path,
    pack: &mut Pack,
    layout: &ModelLayout,
    maps: &[Mmap],
    data_offset: u64,
) -> Result<(), Error> {
    let io = |e| Error::io(tmp, e);
    let mut w = BufWriter::with_capacity(8 << 20, File::create(tmp).map_err(io)?);
    let mut written = 0;
    for (layer, l) in pack.layers.iter_mut().zip(&layout.moe_layers) {
        let len = layer.expert_bytes();
        for (expert, block) in (0u32..).zip(&mut layer.experts) {
            pad(&mut w, block.offset - written).map_err(io)?;
            let mut hasher = blake3::Hasher::new();
            for part in &l.parts {
                let bytes = source(maps, part, expert, l.block)?;
                hasher.update(bytes);
                w.write_all(bytes).map_err(io)?;
            }
            block.hash = *hasher.finalize().as_bytes();
            written = block.offset + len;
        }
    }
    // The last block is padded too, so a direct read of a whole aligned
    // block never runs into the footer or past the end of the file.
    let end = format::align_up(written.max(data_offset), pack.alignment);
    pad(&mut w, end - written).map_err(io)?;
    let head = format::encode_head(pack, data_offset);
    w.write_all(&format::footer(&head)).map_err(io)?;
    let mut file = w.into_inner().map_err(|e| io(e.into_error()))?;
    file.seek(SeekFrom::Start(0)).map_err(io)?;
    file.write_all(&head).map_err(io)?;
    file.sync_all().map_err(io)
}

/// Writes `n` zero bytes; the first call also fills the header gap.
fn pad(w: &mut impl io::Write, n: u64) -> io::Result<()> {
    io::copy(&mut io::repeat(0).take(n), w).map(drop)
}
