//! Writes tiny synthetic GGUF files with Mixture-of-Experts tensors for tests.
//!
//! The writer is deliberately independent of `hotset-model` so that it can serve
//! as an oracle for the reader: offsets, sizes and tensor bytes are computed here
//! from first principles and compared against what the reader reports.
//!
//! ```
//! use hotset_synth::Moe;
//!
//! let gguf = Moe { experts: 4, blocks: 2, ..Moe::default() }.gguf();
//! let bytes = gguf.to_bytes();
//! assert_eq!(&bytes[..4], b"GGUF");
//! assert_eq!(gguf.layout().tensors.len(), gguf.tensors().len());
//! ```

mod moe;
mod write;

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

pub use moe::Moe;

/// A ggml tensor type: id plus the block geometry that determines byte size.
///
/// Ids and sizes match ggml's type table; [`TensorType::custom`] builds types the
/// reader does not know, to exercise its fallback paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorType {
    /// ggml type id as stored in the file.
    pub id: u32,
    /// Elements per block.
    pub block: u64,
    /// Bytes per block.
    pub bytes: u64,
}

impl TensorType {
    /// 32-bit float.
    pub const F32: Self = Self::custom(0, 1, 4);
    /// 16-bit float.
    pub const F16: Self = Self::custom(1, 1, 2);
    /// 8-bit blocks of 32 with an f16 scale.
    pub const Q8_0: Self = Self::custom(8, 32, 34);
    /// 4-bit k-quant, super-blocks of 256.
    pub const Q4_K: Self = Self::custom(12, 256, 144);
    /// 6-bit k-quant, super-blocks of 256.
    pub const Q6_K: Self = Self::custom(14, 256, 210);
    /// bfloat16.
    pub const BF16: Self = Self::custom(30, 1, 2);
    /// Microscaling FP4, blocks of 32.
    pub const MXFP4: Self = Self::custom(39, 32, 17);

    /// A type with an arbitrary id and geometry.
    pub const fn custom(id: u32, block: u64, bytes: u64) -> Self {
        Self { id, block, bytes }
    }

    /// Bytes needed for `elements` values; `elements` must be a multiple of the block.
    pub fn size(self, elements: u64) -> u64 {
        assert_eq!(
            elements % self.block,
            0,
            "element count not a multiple of block size"
        );
        elements / self.block * self.bytes
    }
}

/// A metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// `u8`
    U8(u8),
    /// `i8`
    I8(i8),
    /// `u16`
    U16(u16),
    /// `i16`
    I16(i16),
    /// `u32`
    U32(u32),
    /// `i32`
    I32(i32),
    /// `f32`
    F32(f32),
    /// `bool`
    Bool(bool),
    /// UTF-8 string.
    Str(String),
    /// Array whose elements must all have the same type; empty arrays are written as `u8`.
    Array(Vec<Value>),
    /// `u64`
    U64(u64),
    /// `i64`
    I64(i64),
    /// `f64`
    F64(f64),
}

impl From<&str> for Value {
    fn from(s: &str) -> Self {
        Self::Str(s.to_owned())
    }
}

impl From<u32> for Value {
    fn from(v: u32) -> Self {
        Self::U32(v)
    }
}

/// One tensor declared in a [`Gguf`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tensor {
    /// Full tensor name, e.g. `blk.0.ffn_up_exps.weight`.
    pub name: String,
    /// Dimensions with `dims[0]` the fastest-varying.
    pub dims: Vec<u64>,
    /// Element type.
    pub ty: TensorType,
}

impl Tensor {
    /// Unpadded byte size of the tensor data.
    pub fn size(&self) -> u64 {
        self.ty.size(self.dims.iter().product())
    }
}

/// Where the writer puts one tensor's data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Placed {
    /// Tensor name.
    pub name: String,
    /// Offset relative to the data section.
    pub offset: u64,
    /// Unpadded byte size.
    pub size: u64,
}

/// Where the writer puts the data section and each tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layout {
    /// Absolute file offset of the data section.
    pub data_start: u64,
    /// Tensors in file order.
    pub tensors: Vec<Placed>,
    /// Total file length.
    pub file_len: u64,
}

/// An in-memory description of a GGUF file that can be serialized.
#[derive(Debug, Clone)]
pub struct Gguf {
    version: u32,
    alignment: Option<u32>,
    kv: Vec<(String, Value)>,
    tensors: Vec<Tensor>,
}

impl Default for Gguf {
    fn default() -> Self {
        Self::new()
    }
}

impl Gguf {
    /// An empty version-3 file with the default alignment.
    pub fn new() -> Self {
        Self {
            version: 3,
            alignment: None,
            kv: Vec::new(),
            tensors: Vec::new(),
        }
    }

    /// Sets the version field; 2 and 3 share the same layout.
    #[must_use]
    pub fn version(mut self, version: u32) -> Self {
        self.version = version;
        self
    }

    /// Writes `general.alignment` and aligns the data section and tensors to it.
    #[must_use]
    pub fn alignment(mut self, alignment: u32) -> Self {
        self.alignment = Some(alignment);
        self
    }

    /// Appends a metadata key.
    #[must_use]
    pub fn kv(mut self, key: &str, value: impl Into<Value>) -> Self {
        self.kv.push((key.to_owned(), value.into()));
        self
    }

    /// Appends a tensor; its data is filled with [`expected_byte`].
    #[must_use]
    pub fn tensor(mut self, name: &str, dims: &[u64], ty: TensorType) -> Self {
        assert!(
            !dims.is_empty() && dims.len() <= 4,
            "GGUF tensors have 1 to 4 dimensions"
        );
        assert_eq!(
            dims[0] % ty.block,
            0,
            "{name}: dims[0] must be a multiple of the block size"
        );
        self.tensors.push(Tensor {
            name: name.to_owned(),
            dims: dims.to_vec(),
            ty,
        });
        self
    }

    /// Declared tensors in file order.
    pub fn tensors(&self) -> &[Tensor] {
        &self.tensors
    }

    /// Offsets the writer will use, without materializing the file.
    pub fn layout(&self) -> Layout {
        write::assemble(self).1
    }

    /// Serializes the whole file.
    pub fn to_bytes(&self) -> Vec<u8> {
        write::to_bytes(self)
    }

    /// Writes the file to `path`.
    pub fn write(&self, path: &Path) -> io::Result<()> {
        fs::write(path, self.to_bytes())
    }

    /// Splits the tensors over `count` files the way `llama-gguf-split` does.
    ///
    /// Files are named `{prefix}-{n:05}-of-{count:05}.gguf` inside `dir`. All metadata
    /// goes into the first file; every file carries `split.no`, `split.count` and
    /// `split.tensors.count`. Only the first file gets `general.alignment`, so the
    /// others use the default alignment, as upstream does.
    pub fn write_split(&self, dir: &Path, prefix: &str, count: u16) -> io::Result<Vec<PathBuf>> {
        assert!(
            count >= 1 && usize::from(count) <= self.tensors.len(),
            "every split needs a tensor"
        );
        let len = self.tensors.len();
        let total = i32::try_from(len).expect("tensor count fits in i32");
        let mut paths = Vec::new();
        for no in 0..count {
            // Cut at i * len / count so that every file gets at least one tensor.
            let cut = |i: u16| usize::from(i) * len / usize::from(count);
            let mut shard = Gguf {
                version: self.version,
                alignment: if no == 0 { self.alignment } else { None },
                kv: if no == 0 { self.kv.clone() } else { Vec::new() },
                tensors: self.tensors[cut(no)..cut(no + 1)].to_vec(),
            };
            shard.kv.push(("split.no".to_owned(), Value::U16(no)));
            shard.kv.push(("split.count".to_owned(), Value::U16(count)));
            shard
                .kv
                .push(("split.tensors.count".to_owned(), Value::I32(total)));
            let path = dir.join(format!("{prefix}-{:05}-of-{count:05}.gguf", no + 1));
            shard.write(&path)?;
            paths.push(path);
        }
        Ok(paths)
    }
}

/// The byte the writer stores at `pos` inside the data of tensor `name`.
///
/// Derived from the name so that splitting or reordering tensors keeps their
/// content, and so that every expert slice of a stacked tensor differs.
pub fn expected_byte(name: &str, pos: u64) -> u8 {
    content(name)(pos)
}

/// [`expected_byte`] with the name hash computed once, for whole tensors.
pub(crate) fn content(name: &str) -> impl Fn(u64) -> u8 {
    let seed = name.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    });
    move |pos| (seed.wrapping_add(pos.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 56) as u8
}
