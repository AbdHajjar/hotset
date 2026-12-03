use std::collections::HashSet;

use crate::{Error, GgmlType};

const DEFAULT_ALIGNMENT: u64 = 32;
const ARRAY: u32 = 9;
// Limits from the GGUF specification.
const MAX_KEY: u64 = 65_535;
const MAX_NAME: u64 = 64;

/// A metadata value; array contents are skipped because hotset reads no array keys.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    /// Invalid UTF-8 is replaced, as keys and names are compared as text.
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array,
}

impl Value {
    /// The value as `u64` if it is an integer that is not negative.
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v.into()),
            Self::U16(v) => Some(v.into()),
            Self::U32(v) => Some(v.into()),
            Self::U64(v) => Some(v),
            Self::I8(v) => u64::try_from(v).ok(),
            Self::I16(v) => u64::try_from(v).ok(),
            Self::I32(v) => u64::try_from(v).ok(),
            Self::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    /// The value as a string slice if it is a string.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }
}

/// One tensor info entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    /// Full name, e.g. `blk.3.ffn_down_exps.weight`.
    pub name: String,
    /// Dimensions, `dims[0]` fastest-varying; 1 to 4 entries.
    pub dims: Vec<u64>,
    /// Element type.
    pub ty: GgmlType,
    /// Offset of the data relative to the data section.
    pub offset: u64,
}

impl TensorInfo {
    /// Number of elements; the parser guarantees it fits in `i64`.
    pub fn elements(&self) -> u64 {
        self.dims.iter().product()
    }

    /// Byte size from the type table, or `None` for a type hotset does not know.
    pub fn size(&self) -> Option<u64> {
        let (block, bytes) = self.ty.block()?;
        // Parse checked that dims[0] is a multiple of the block and the product fits.
        (self.elements() / block).checked_mul(bytes)
    }
}

/// The parsed header, metadata and tensor infos of one GGUF file.
#[derive(Debug, Clone, PartialEq)]
pub struct Gguf {
    /// Format version, 2 or 3.
    pub version: u32,
    /// Alignment of the data section and of tensor offsets.
    pub alignment: u64,
    /// Metadata in file order.
    pub metadata: Vec<(String, Value)>,
    /// Tensor infos in file order.
    pub tensors: Vec<TensorInfo>,
    /// Bytes from the file start to the end of the tensor infos.
    pub header_len: u64,
    /// Absolute offset of the data section.
    pub data_start: u64,
}

impl Gguf {
    /// Parses the header, metadata and tensor infos at the start of `bytes`.
    ///
    /// Tensor data is not touched; `bytes` may be a memory map of a large file.
    pub fn parse(bytes: &[u8]) -> Result<Self, Error> {
        let mut r = Reader { bytes, pos: 0 };
        let magic = r.take(4, "magic")?;
        if magic != b"GGUF" {
            return Err(Error::NotGguf(magic.try_into().expect("took 4 bytes")));
        }
        let version = r.u32("version")?;
        if !matches!(version, 2 | 3) {
            return Err(Error::Version(version));
        }
        let n_tensors = r.u64("tensor count")?;
        let n_kv = r.u64("metadata count")?;

        let mut metadata = Vec::new();
        let mut keys = HashSet::new();
        for _ in 0..n_kv {
            let key = r.string(MAX_KEY, "metadata key")?;
            if !keys.insert(key.clone()) {
                return Err(Error::Malformed(format!("duplicate metadata key `{key}`")));
            }
            let ty = r.u32("metadata type")?;
            let value = if ty == ARRAY {
                let elem = r.u32("array type")?;
                let len = r.u64("array length")?;
                r.skip_array(elem, len)?;
                Value::Array
            } else {
                r.value(ty)?
            };
            metadata.push((key, value));
        }

        let alignment = match metadata.iter().find(|(k, _)| k == "general.alignment") {
            None => DEFAULT_ALIGNMENT,
            Some((_, Value::U32(a))) if a.is_power_of_two() => u64::from(*a),
            Some((_, v)) => {
                return Err(Error::Malformed(format!(
                    "general.alignment must be a u32 power of two, found {v:?}"
                )));
            }
        };

        let mut tensors = Vec::new();
        let mut names = HashSet::new();
        for _ in 0..n_tensors {
            let t = r.tensor_info()?;
            if t.offset % alignment != 0 {
                return Err(Error::Malformed(format!(
                    "tensor `{}` starts at offset {}, which is not a multiple of the alignment {alignment}",
                    t.name, t.offset
                )));
            }
            if !names.insert(t.name.clone()) {
                return Err(Error::Malformed(format!(
                    "duplicate tensor name `{}`",
                    t.name
                )));
            }
            tensors.push(t);
        }

        let header_len = r.pos as u64;
        Ok(Self {
            version,
            alignment,
            metadata,
            tensors,
            header_len,
            data_start: header_len.next_multiple_of(alignment),
        })
    }

    /// Looks up a metadata value by key.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: u64, what: &'static str) -> Result<&'a [u8], Error> {
        let rest = &self.bytes[self.pos..];
        let n = usize::try_from(n)
            .ok()
            .filter(|&n| n <= rest.len())
            .ok_or(Error::Truncated {
                at: self.bytes.len() as u64,
                what,
            })?;
        self.pos += n;
        Ok(&rest[..n])
    }

    fn array<const N: usize>(&mut self, what: &'static str) -> Result<[u8; N], Error> {
        Ok(self.take(N as u64, what)?.try_into().expect("took N bytes"))
    }

    fn u32(&mut self, what: &'static str) -> Result<u32, Error> {
        self.array(what).map(u32::from_le_bytes)
    }

    fn u64(&mut self, what: &'static str) -> Result<u64, Error> {
        self.array(what).map(u64::from_le_bytes)
    }

    fn string(&mut self, max: u64, what: &'static str) -> Result<String, Error> {
        let len = self.u64(what)?;
        if len > max {
            return Err(Error::Malformed(format!(
                "{what} is {len} bytes long, GGUF allows at most {max}"
            )));
        }
        Ok(String::from_utf8_lossy(self.take(len, what)?).into_owned())
    }

    fn value(&mut self, ty: u32) -> Result<Value, Error> {
        const W: &str = "metadata value";
        Ok(match ty {
            0 => Value::U8(u8::from_le_bytes(self.array(W)?)),
            1 => Value::I8(i8::from_le_bytes(self.array(W)?)),
            2 => Value::U16(u16::from_le_bytes(self.array(W)?)),
            3 => Value::I16(i16::from_le_bytes(self.array(W)?)),
            4 => Value::U32(u32::from_le_bytes(self.array(W)?)),
            5 => Value::I32(i32::from_le_bytes(self.array(W)?)),
            6 => Value::F32(f32::from_le_bytes(self.array(W)?)),
            7 => Value::Bool(self.array::<1>(W)?[0] != 0),
            8 => Value::Str(self.string(u64::MAX, W)?),
            10 => Value::U64(u64::from_le_bytes(self.array(W)?)),
            11 => Value::I64(i64::from_le_bytes(self.array(W)?)),
            12 => Value::F64(f64::from_le_bytes(self.array(W)?)),
            _ => {
                return Err(Error::Malformed(format!(
                    "unknown metadata value type {ty}"
                )));
            }
        })
    }

    fn skip_array(&mut self, elem: u32, len: u64) -> Result<(), Error> {
        const W: &str = "array elements";
        let width = match elem {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => {
                // Each string consumes at least its 8-byte length, so this loop ends.
                for _ in 0..len {
                    let n = self.u64(W)?;
                    self.take(n, W)?;
                }
                return Ok(());
            }
            _ => {
                return Err(Error::Malformed(format!(
                    "array of unsupported value type {elem}"
                )));
            }
        };
        let bytes = len.checked_mul(width).ok_or(Error::Truncated {
            at: self.bytes.len() as u64,
            what: W,
        })?;
        self.take(bytes, W).map(drop)
    }

    fn tensor_info(&mut self) -> Result<TensorInfo, Error> {
        let name = self.string(MAX_NAME, "tensor name")?;
        let n_dims = self.u32("tensor dimension count")?;
        if !(1..=4).contains(&n_dims) {
            return Err(Error::Malformed(format!(
                "tensor `{name}` has {n_dims} dimensions, GGUF allows 1 to 4"
            )));
        }
        let mut dims = Vec::with_capacity(4);
        let mut elements: u64 = 1;
        for _ in 0..n_dims {
            let d = i64::from_le_bytes(self.array("tensor dimension")?);
            let d = u64::try_from(d).map_err(|_| {
                Error::Malformed(format!("tensor `{name}` has negative dimension {d}"))
            })?;
            elements = elements
                .checked_mul(d)
                .filter(|&e| i64::try_from(e).is_ok())
                .ok_or_else(|| {
                    Error::Malformed(format!("tensor `{name}` has too many elements"))
                })?;
            dims.push(d);
        }
        let ty = GgmlType(self.u32("tensor type")?);
        if let Some((block, _)) = ty.block() {
            if dims[0] % block != 0 {
                return Err(Error::Malformed(format!(
                    "tensor `{name}` rows of {} elements are not a multiple of the {ty} block size {block}",
                    dims[0]
                )));
            }
        }
        let offset = self.u64("tensor offset")?;
        let t = TensorInfo {
            name,
            dims,
            ty,
            offset,
        };
        if ty.block().is_some() && t.size().is_none() {
            return Err(Error::Malformed(format!(
                "tensor `{}` is larger than 2^64 bytes",
                t.name
            )));
        }
        Ok(t)
    }
}
