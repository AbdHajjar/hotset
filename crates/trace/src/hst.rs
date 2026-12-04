//! The `.hst` trace file format, version 1.
//!
//! All integers are little-endian.
//!
//! ```text
//! header   magic "HSTRACE\0" (8 bytes), version u16 = 1,
//!          metadata length u32, metadata as UTF-8 JSON (`Meta`)
//! chunk*   token count u32 (1 to 65536), compressed length u64,
//!          one zstd frame holding the chunk's columns back to back:
//!          seq u32[n], pos u32[n], phase u8[n] (0 prefill, 1 decode),
//!          ubatch u32[n], then for each layer in metadata order the
//!          expert ids u16[n * top_k], token-major; at most 64 MiB
//!          decompressed
//! footer   chunk count u32, then per chunk its offset u64, first token
//!          u64 and token count u32; then the footer offset u64 and the
//!          magic again
//! ```
//!
//! Readers check every structural field and run the same validation as
//! [`Trace::validate`] on every chunk, so a file that reads is a valid trace.

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use ruzstd::decoding::StreamingDecoder;
use ruzstd::encoding::{CompressionLevel, compress_to_vec};

use crate::{Error, Meta, Phase, Tokens, Trace, Validator};

const MAGIC: &[u8; 8] = b"HSTRACE\0";
const VERSION: u16 = 1;
const CHUNK_TOKENS: usize = 65_536;
/// Decompressed bytes per chunk; bounds the memory a reader needs per chunk.
const CHUNK_BYTES: usize = 64 << 20;
const INDEX_ENTRY: usize = 20;
const TAIL: usize = 16;

/// Writes `trace` to the file at `path`.
///
/// Writes `<path>.tmp` first and renames it once complete, so `path` is
/// either the old file or the new trace. An existing `<path>.tmp` is
/// replaced only if an interrupted write left it.
pub fn write(path: &Path, trace: &Trace) -> Result<(), Error> {
    let io = |path: &Path, source| Error::Io {
        path: path.into(),
        source,
    };
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    let file = create_new(&tmp).map_err(|e| io(&tmp, e))?;
    let result =
        write_file(file, trace).and_then(|()| fs::rename(&tmp, path).map_err(|e| io(path, e)));
    if result.is_err() {
        // Best effort: the error that matters is the one being returned.
        let _ = fs::remove_file(&tmp);
    }
    result
}

/// Creates `tmp`, replacing only a file an interrupted write left: shorter
/// than the magic or starting with it.
fn create_new(tmp: &Path) -> std::io::Result<fs::File> {
    match fs::File::create_new(tmp) {
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            let mut head = [0; 8];
            let ours = match fs::File::open(tmp).and_then(|mut f| f.read_exact(&mut head)) {
                Ok(()) => &head == MAGIC,
                Err(e) => e.kind() == std::io::ErrorKind::UnexpectedEof,
            };
            if !ours {
                return Err(std::io::Error::new(
                    e.kind(),
                    "the file exists and was not left by a trace write; move it away and run again",
                ));
            }
            fs::File::create(tmp)
        }
        created => created,
    }
}

/// Writes `trace` to `file`, syncs and closes it.
fn write_file(file: fs::File, trace: &Trace) -> Result<(), Error> {
    let mut out = std::io::BufWriter::new(file);
    write_to(&mut out, trace)?;
    // Synced before the rename, or a crash could replace the old trace with
    // an empty file.
    out.into_inner()
        .map_err(std::io::IntoInnerError::into_error)?
        .sync_all()?;
    Ok(())
}

/// Validates `trace` and writes it in `.hst` format.
pub fn write_to(mut out: impl Write, trace: &Trace) -> Result<(), Error> {
    trace.validate()?;
    let meta = serde_json::to_vec(&trace.meta).expect("metadata serializes");
    let meta_len = u32::try_from(meta.len())
        .map_err(|_| Error::Invalid("metadata is larger than 4 GiB".into()))?;
    let mut pos = 0u64;
    let mut put = |out: &mut dyn Write, bytes: &[u8]| -> Result<u64, Error> {
        out.write_all(bytes)?;
        let at = pos;
        pos += bytes.len() as u64;
        Ok(at)
    };
    put(&mut out, MAGIC)?;
    put(&mut out, &VERSION.to_le_bytes())?;
    put(&mut out, &meta_len.to_le_bytes())?;
    put(&mut out, &meta)?;

    let token_bytes = token_bytes(&trace.meta);
    if token_bytes > CHUNK_BYTES {
        return Err(Error::Invalid(format!(
            "one token holds {token_bytes} bytes of routing data; .hst allows at most {CHUNK_BYTES}"
        )));
    }
    let per_chunk = (CHUNK_BYTES / token_bytes).min(CHUNK_TOKENS);
    let mut index = Vec::new();
    let t = &trace.tokens;
    for start in (0..t.len()).step_by(per_chunk) {
        let end = (start + per_chunk).min(t.len());
        let mut raw = Vec::new();
        for v in &t.seq[start..end] {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        for v in &t.pos[start..end] {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        raw.extend(t.phase[start..end].iter().map(|&p| p as u8));
        for v in &t.ubatch[start..end] {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        for (ids, l) in t.experts.iter().zip(&trace.meta.layers) {
            let k = l.top_k as usize;
            for id in &ids[start * k..end * k] {
                raw.extend_from_slice(&id.to_le_bytes());
            }
        }
        let frame = compress_to_vec(raw.as_slice(), CompressionLevel::Fastest);
        let n = u32::try_from(end - start).expect("chunks hold at most 65536 tokens");
        let offset = put(&mut out, &n.to_le_bytes())?;
        put(&mut out, &(frame.len() as u64).to_le_bytes())?;
        put(&mut out, &frame)?;
        index.push((offset, start as u64, n));
    }

    let n_chunks = u32::try_from(index.len()).expect("fewer than 2^32 chunks");
    let footer = put(&mut out, &n_chunks.to_le_bytes())?;
    for (offset, first, n) in index {
        put(&mut out, &offset.to_le_bytes())?;
        put(&mut out, &first.to_le_bytes())?;
        put(&mut out, &n.to_le_bytes())?;
    }
    put(&mut out, &footer.to_le_bytes())?;
    put(&mut out, MAGIC)?;
    Ok(())
}

/// Reads and validates the `.hst` file at `path`.
pub fn read(path: &Path) -> Result<Trace, Error> {
    let bytes = fs::read(path).map_err(|source| Error::Io {
        path: path.into(),
        source,
    })?;
    read_bytes(&bytes)
}

/// Reads and validates a `.hst` file held in memory.
pub fn read_bytes(bytes: &[u8]) -> Result<Trace, Error> {
    let mut r = Cursor { bytes, pos: 0 };
    if r.take(8)? != MAGIC {
        return Err(malformed("not a hotset trace (bad magic)".into()));
    }
    let version = r.u16()?;
    if version != VERSION {
        return Err(Error::Unsupported(format!(
            ".hst version {version}; this build reads version {VERSION}"
        )));
    }
    let meta_len = r.u32()? as usize;
    let meta: Meta = serde_json::from_slice(r.take(meta_len)?)
        .map_err(|e| malformed(format!("metadata: {e}")))?;
    let mut check = Validator::new(&meta)?;

    let tail_at = bytes
        .len()
        .checked_sub(TAIL)
        .filter(|&at| at >= r.pos)
        .ok_or_else(|| malformed("file ends before the footer".into()))?;
    let mut tail = Cursor {
        bytes,
        pos: tail_at,
    };
    let footer_at = tail.u64()?;
    if tail.take(8)? != MAGIC {
        return Err(malformed("bad magic at the end of the file".into()));
    }
    let footer_start = usize::try_from(footer_at)
        .ok()
        .filter(|&at| at >= r.pos && at <= tail_at)
        .ok_or_else(|| malformed(format!("footer offset {footer_at} is out of range")))?;
    let mut footer = Cursor {
        bytes: &bytes[..tail_at],
        pos: footer_start,
    };
    // Chunks must end where the footer starts.
    r.bytes = &bytes[..footer_start];
    let n_chunks = footer.u32()? as usize;
    if (footer.bytes.len() - footer.pos) as u64 != n_chunks as u64 * INDEX_ENTRY as u64 {
        return Err(malformed(format!(
            "footer lists {n_chunks} chunks but holds {} bytes",
            footer.bytes.len() - footer.pos
        )));
    }

    let token_bytes = token_bytes(&meta);
    let mut tokens = Tokens::new(meta.layers.len());
    for _ in 0..n_chunks {
        let (offset, first, n) = (footer.u64()?, footer.u64()?, footer.u32()?);
        if offset != r.pos as u64 || first != tokens.len() as u64 {
            return Err(malformed(format!(
                "chunk index entry ({offset}, {first}) does not match the chunk at byte {} starting with token {}",
                r.pos,
                tokens.len()
            )));
        }
        let at = r.pos;
        let count = r.u32()?;
        let packed = r.u64()?;
        if count != n || !(1..=CHUNK_TOKENS).contains(&(n as usize)) {
            return Err(malformed(format!(
                "chunk at byte {at} holds {count} tokens, index says {n}; expected 1 to {CHUNK_TOKENS}"
            )));
        }
        let len = n as usize * token_bytes;
        let packed = usize::try_from(packed)
            .ok()
            .filter(|_| len <= CHUNK_BYTES)
            .ok_or_else(|| malformed(format!("chunk at byte {at} is too large")))?;
        let frame = r.take(packed)?;
        let raw = inflate(frame, len)
            .map_err(|reason| malformed(format!("chunk at byte {at}: {reason}")))?;
        let chunk = columns(&raw, n as usize, &meta)
            .map_err(|reason| malformed(format!("chunk at byte {at}: {reason}")))?;
        check.tokens(&chunk)?;
        tokens.append(chunk);
    }
    if r.pos != footer_start {
        return Err(malformed(format!(
            "{} bytes between the last chunk and the footer",
            footer_start - r.pos
        )));
    }
    Ok(Trace { meta, tokens })
}

/// Bytes of one token's columns.
fn token_bytes(meta: &Meta) -> usize {
    13 + meta
        .layers
        .iter()
        .map(|l| 2 * l.top_k as usize)
        .sum::<usize>()
}

/// Decompresses one zstd frame that must expand to exactly `len` bytes.
fn inflate(frame: &[u8], len: usize) -> Result<Vec<u8>, String> {
    let mut src = frame;
    let decoder = StreamingDecoder::new(&mut src).map_err(|e| e.to_string())?;
    let mut raw = Vec::new();
    // One byte more than expected detects frames that expand further.
    decoder
        .take(len as u64 + 1)
        .read_to_end(&mut raw)
        .map_err(|e| e.to_string())?;
    if raw.len() != len {
        return Err(format!("expands to {} bytes, expected {len}", raw.len()));
    }
    if !src.is_empty() {
        return Err(format!("{} bytes follow the zstd frame", src.len()));
    }
    Ok(raw)
}

/// Splits decompressed chunk bytes into token columns.
fn columns(raw: &[u8], n: usize, meta: &Meta) -> Result<Tokens, String> {
    let (seq, rest) = raw.split_at(4 * n);
    let (pos, rest) = rest.split_at(4 * n);
    let (phase, rest) = rest.split_at(n);
    let (ubatch, mut rest) = rest.split_at(4 * n);
    let u32s = |b: &[u8]| {
        b.chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().expect("4 bytes")))
            .collect()
    };
    let phase = phase
        .iter()
        .map(|&p| match p {
            0 => Ok(Phase::Prefill),
            1 => Ok(Phase::Decode),
            _ => Err(format!("unknown phase {p}")),
        })
        .collect::<Result<_, _>>()?;
    let mut experts = Vec::with_capacity(meta.layers.len());
    for l in &meta.layers {
        let (ids, next) = rest.split_at(2 * n * l.top_k as usize);
        experts.push(
            ids.chunks_exact(2)
                .map(|c| u16::from_le_bytes(c.try_into().expect("2 bytes")))
                .collect(),
        );
        rest = next;
    }
    Ok(Tokens {
        seq: u32s(seq),
        pos: u32s(pos),
        phase,
        ubatch: u32s(ubatch),
        experts,
    })
}

fn malformed(reason: String) -> Error {
    Error::Malformed {
        what: ".hst file",
        reason,
    }
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        let rest = &self.bytes[self.pos..];
        if n > rest.len() {
            return Err(malformed(format!(
                "truncated: {n} bytes needed at byte {}, {} left",
                self.pos,
                rest.len()
            )));
        }
        self.pos += n;
        Ok(&rest[..n])
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], Error> {
        Ok(self.take(N)?.try_into().expect("took N bytes"))
    }

    fn u16(&mut self) -> Result<u16, Error> {
        self.array().map(u16::from_le_bytes)
    }

    fn u32(&mut self) -> Result<u32, Error> {
        self.array().map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Result<u64, Error> {
        self.array().map(u64::from_le_bytes)
    }
}
