use hotset_model::{Fingerprint, GgmlType, PartKind};

use crate::{Block, Error, Layer, Pack, Part};

const MAGIC: &[u8; 8] = b"HSPACK\0\0";
const END: &[u8; 8] = b"HSPKEND\0";
const VERSION: u16 = 1;
pub(crate) const HEADER_LEN: u64 = 64;
pub(crate) const FOOTER_LEN: u64 = 40;
const PART_LEN: u64 = 24;
const ENTRY_LEN: u64 = 40;
const LAYER_LEN: u64 = 16;
/// The smallest layer record: one part and one expert.
const MIN_LAYER_LEN: u64 = LAYER_LEN + PART_LEN + ENTRY_LEN;

pub(crate) fn check_alignment(alignment: u32) -> Result<(), Error> {
    if !(512..=1 << 30).contains(&alignment) || !alignment.is_power_of_two() {
        return Err(Error::Alignment(alignment));
    }
    Ok(())
}

pub(crate) fn align_up(n: u64, alignment: u32) -> u64 {
    n.next_multiple_of(u64::from(alignment))
}

/// Bytes of the index for `pack`'s counts; hashes and offsets do not change it.
pub(crate) fn index_len(pack: &Pack) -> u64 {
    let layers: u64 = pack
        .layers
        .iter()
        .map(|l| LAYER_LEN + PART_LEN * l.parts.len() as u64 + ENTRY_LEN * l.experts.len() as u64)
        .sum();
    4 + 8 * pack.classes.len() as u64 + 4 + layers
}

/// Header and index of `pack`, whose data starts at `data_offset`.
pub(crate) fn encode_head(pack: &Pack, data_offset: u64) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&pack.alignment.to_le_bytes());
    out.extend_from_slice(&pack.fingerprint.0);
    out.extend_from_slice(&index_len(pack).to_le_bytes());
    out.extend_from_slice(&data_offset.to_le_bytes());
    put_u32(&mut out, pack.classes.len());
    for class in &pack.classes {
        out.extend_from_slice(&class.to_le_bytes());
    }
    put_u32(&mut out, pack.layers.len());
    for layer in &pack.layers {
        out.extend_from_slice(&layer.block.to_le_bytes());
        out.extend_from_slice(&layer.class.to_le_bytes());
        put_u32(&mut out, layer.parts.len());
        put_u32(&mut out, layer.experts.len());
        for part in &layer.parts {
            out.extend_from_slice(&kind_code(part.kind).to_le_bytes());
            out.extend_from_slice(&part.dtype.0.to_le_bytes());
            out.extend_from_slice(&part.offset.to_le_bytes());
            out.extend_from_slice(&part.len.to_le_bytes());
        }
        for block in &layer.experts {
            out.extend_from_slice(&block.offset.to_le_bytes());
            out.extend_from_slice(&block.hash);
        }
    }
    debug_assert_eq!(out.len() as u64, HEADER_LEN + index_len(pack));
    out
}

pub(crate) fn footer(head: &[u8]) -> Vec<u8> {
    let mut out = blake3::hash(head).as_bytes().to_vec();
    out.extend_from_slice(END);
    out
}

fn put_u32(out: &mut Vec<u8>, n: usize) {
    let n = u32::try_from(n).expect("counts come from u32 model fields");
    out.extend_from_slice(&n.to_le_bytes());
}

fn kind_code(kind: PartKind) -> u32 {
    match kind {
        PartKind::Gate => 0,
        PartKind::Up => 1,
        PartKind::GateUp => 2,
        PartKind::Down => 3,
    }
}

fn kind_from(code: u32) -> Option<PartKind> {
    Some(match code {
        0 => PartKind::Gate,
        1 => PartKind::Up,
        2 => PartKind::GateUp,
        3 => PartKind::Down,
        _ => return None,
    })
}

fn bad(reason: impl Into<String>) -> Error {
    Error::Malformed(reason.into())
}

pub(crate) fn parse(file: &[u8]) -> Result<Pack, Error> {
    let file_len = file.len() as u64;
    let footer_at = file_len
        .checked_sub(FOOTER_LEN)
        .filter(|&f| f >= HEADER_LEN)
        .ok_or_else(|| bad("the file is shorter than header and footer"))?;
    let mut r = Reader(&file[..64]);
    if r.take(8)? != MAGIC {
        return Err(bad("the file does not start with HSPACK"));
    }
    let version = r.u16()?;
    if version != VERSION {
        return Err(bad(format!(
            "version {version} is not supported, this build reads version {VERSION}"
        )));
    }
    if r.u16()? != 0 {
        return Err(bad("the reserved header field is not zero"));
    }
    let alignment = r.u32()?;
    check_alignment(alignment)?;
    let fingerprint = Fingerprint(r.take(32)?.try_into().expect("took 32 bytes"));
    let index_len = r.u64()?;
    let data_offset = r.u64()?;
    let index_end = HEADER_LEN
        .checked_add(index_len)
        .filter(|&end| end <= data_offset && data_offset <= footer_at)
        .ok_or_else(|| bad("the index does not end before the data"))?;
    if !data_offset.is_multiple_of(u64::from(alignment)) {
        return Err(bad("the data offset is not aligned"));
    }
    let footer = &file[to_usize(footer_at)..];
    if &footer[32..] != END {
        return Err(bad("the footer magic is missing; the write did not finish"));
    }
    if blake3::hash(&file[..to_usize(index_end)]).as_bytes() != &footer[..32] {
        return Err(bad("the index hash does not match"));
    }

    let mut r = Reader(&file[64..to_usize(index_end)]);
    let n_classes = r.count(8)?;
    let classes = (0..n_classes)
        .map(|_| r.u64())
        .collect::<Result<Vec<_>, _>>()?;
    let n_layers = r.count(MIN_LAYER_LEN)?;
    let mut layers: Vec<Layer> = Vec::with_capacity(n_layers);
    let mut spans = Vec::new();
    for _ in 0..n_layers {
        let block = r.u32()?;
        if layers.last().is_some_and(|l| l.block >= block) {
            return Err(bad("layers are not in increasing block order"));
        }
        let class = r.u32()?;
        let n_parts = r.count(PART_LEN)?;
        let n_experts = r.count(ENTRY_LEN)?;
        if n_parts == 0 || n_experts == 0 {
            return Err(bad(format!("block {block} has no parts or no experts")));
        }
        let mut parts = Vec::with_capacity(n_parts);
        let mut len = 0u64;
        for _ in 0..n_parts {
            let kind = kind_from(r.u32()?).ok_or_else(|| bad("unknown part kind"))?;
            let part = Part {
                kind,
                dtype: GgmlType(r.u32()?),
                offset: r.u64()?,
                len: r.u64()?,
            };
            if part.offset != len || part.len == 0 {
                return Err(bad(format!("block {block}: parts are not back to back")));
            }
            len = len
                .checked_add(part.len)
                .ok_or_else(|| bad("part lengths overflow"))?;
            parts.push(part);
        }
        if classes.get(class as usize) != Some(&len) {
            return Err(bad(format!(
                "block {block}: size class {class} does not hold {len}-byte experts"
            )));
        }
        let mut experts = Vec::with_capacity(n_experts);
        for _ in 0..n_experts {
            let entry = Block {
                offset: r.u64()?,
                hash: r.take(32)?.try_into().expect("took 32 bytes"),
            };
            let in_bounds = entry.offset >= data_offset
                && entry.offset.is_multiple_of(u64::from(alignment))
                && entry
                    .offset
                    .checked_add(len)
                    .is_some_and(|end| end <= footer_at);
            if !in_bounds {
                return Err(bad(format!(
                    "block {block}, expert {}: the offset is unaligned or out of bounds",
                    experts.len()
                )));
            }
            spans.push((entry.offset, len));
            experts.push(entry);
        }
        layers.push(Layer {
            block,
            class,
            parts,
            experts,
        });
    }
    if !r.0.is_empty() {
        return Err(bad("bytes left after the index"));
    }
    spans.sort_unstable();
    if spans.windows(2).any(|w| w[0].0 + w[0].1 > w[1].0) {
        return Err(bad("two expert blocks overlap"));
    }
    Ok(Pack {
        alignment,
        fingerprint,
        classes,
        layers,
    })
}

/// Offsets and lengths bounded by a slice, or by a parsed pack's file length.
pub(crate) fn to_usize(n: u64) -> usize {
    usize::try_from(n).expect("bounded by a slice length")
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        if self.0.len() < n {
            return Err(bad("the index ends early"));
        }
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(head)
    }

    fn u16(&mut self) -> Result<u16, Error> {
        Ok(u16::from_le_bytes(
            self.take(2)?.try_into().expect("2 bytes"),
        ))
    }

    fn u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("4 bytes"),
        ))
    }

    fn u64(&mut self) -> Result<u64, Error> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().expect("8 bytes"),
        ))
    }

    /// A `u32` count of items of `item_len` bytes that must fit in the rest.
    fn count(&mut self, item_len: u64) -> Result<usize, Error> {
        let n = self.u32()?;
        if u64::from(n) * item_len > self.0.len() as u64 {
            return Err(bad("a count exceeds the index"));
        }
        Ok(n as usize)
    }
}
