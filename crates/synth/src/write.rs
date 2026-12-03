use crate::{Gguf, Layout, Placed, Value, content};

const DEFAULT_ALIGNMENT: u64 = 32;

fn pad(offset: u64, alignment: u64) -> u64 {
    offset.next_multiple_of(alignment)
}

/// Header bytes plus the layout; offsets depend only on tensor sizes, so the
/// header is built once with its final offsets.
pub(crate) fn assemble(g: &Gguf) -> (Vec<u8>, Layout) {
    let align = g.alignment.map_or(DEFAULT_ALIGNMENT, u64::from);
    let mut offset = 0;
    let mut placed = Vec::with_capacity(g.tensors.len());
    for t in &g.tensors {
        placed.push(Placed {
            name: t.name.clone(),
            offset,
            size: t.size(),
        });
        offset = pad(offset + t.size(), align);
    }
    let header = header_bytes(g, &placed);
    let data_start = pad(header.len() as u64, align);
    let layout = Layout {
        data_start,
        tensors: placed,
        file_len: data_start + offset,
    };
    (header, layout)
}

pub(crate) fn to_bytes(g: &Gguf) -> Vec<u8> {
    let (mut out, layout) = assemble(g);
    for p in &layout.tensors {
        out.resize(to_usize(layout.data_start + p.offset), 0);
        out.extend((0..p.size).map(content(&p.name)));
    }
    out.resize(to_usize(layout.file_len), 0);
    out
}

fn header_bytes(g: &Gguf, placed: &[Placed]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&g.version.to_le_bytes());
    out.extend_from_slice(&(g.tensors.len() as u64).to_le_bytes());
    let n_kv = g.kv.len() + usize::from(g.alignment.is_some());
    out.extend_from_slice(&(n_kv as u64).to_le_bytes());

    if let Some(alignment) = g.alignment {
        put_kv(&mut out, "general.alignment", &Value::U32(alignment));
    }
    for (key, value) in &g.kv {
        put_kv(&mut out, key, value);
    }
    for (t, p) in g.tensors.iter().zip(placed) {
        put_str(&mut out, &t.name);
        out.extend_from_slice(
            &u32::try_from(t.dims.len())
                .expect("at most 4 dims")
                .to_le_bytes(),
        );
        for d in &t.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&t.ty.id.to_le_bytes());
        out.extend_from_slice(&p.offset.to_le_bytes());
    }
    out
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn put_kv(out: &mut Vec<u8>, key: &str, value: &Value) {
    put_str(out, key);
    out.extend_from_slice(&type_id(value).to_le_bytes());
    put_value(out, value);
}

fn type_id(value: &Value) -> u32 {
    match value {
        Value::U8(_) => 0,
        Value::I8(_) => 1,
        Value::U16(_) => 2,
        Value::I16(_) => 3,
        Value::U32(_) => 4,
        Value::I32(_) => 5,
        Value::F32(_) => 6,
        Value::Bool(_) => 7,
        Value::Str(_) => 8,
        Value::Array(_) => 9,
        Value::U64(_) => 10,
        Value::I64(_) => 11,
        Value::F64(_) => 12,
    }
}

fn put_value(out: &mut Vec<u8>, value: &Value) {
    match value {
        Value::U8(v) => out.push(*v),
        Value::I8(v) => out.extend_from_slice(&v.to_le_bytes()),
        Value::U16(v) => out.extend_from_slice(&v.to_le_bytes()),
        Value::I16(v) => out.extend_from_slice(&v.to_le_bytes()),
        Value::U32(v) => out.extend_from_slice(&v.to_le_bytes()),
        Value::I32(v) => out.extend_from_slice(&v.to_le_bytes()),
        Value::F32(v) => out.extend_from_slice(&v.to_le_bytes()),
        Value::Bool(v) => out.push(u8::from(*v)),
        Value::Str(s) => put_str(out, s),
        Value::Array(items) => {
            let elem = items.first().map_or(0, type_id);
            assert!(
                items.iter().all(|v| type_id(v) == elem),
                "array elements must share one type"
            );
            out.extend_from_slice(&elem.to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for item in items {
                put_value(out, item);
            }
        }
        Value::U64(v) => out.extend_from_slice(&v.to_le_bytes()),
        Value::I64(v) => out.extend_from_slice(&v.to_le_bytes()),
        Value::F64(v) => out.extend_from_slice(&v.to_le_bytes()),
    }
}

fn to_usize(n: u64) -> usize {
    usize::try_from(n).expect("synthetic files fit in memory")
}
