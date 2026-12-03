//! Reader for little-endian signed integer arrays in `NumPy` `.npy` files.

use std::fs;
use std::path::Path;

use crate::Error;

/// Shape and values of an integer array in C order.
#[derive(Debug)]
pub(crate) struct Array {
    pub shape: Vec<usize>,
    pub values: Vec<i64>,
}

pub(crate) fn read(path: &Path) -> Result<Array, Error> {
    let bytes = fs::read(path).map_err(|source| Error::Io {
        path: path.into(),
        source,
    })?;
    parse(&bytes).map_err(|reason| Error::Malformed {
        what: ".npy file",
        reason: format!("{}: {reason}", path.display()),
    })
}

fn parse(bytes: &[u8]) -> Result<Array, String> {
    let (magic, rest) = bytes.split_at_checked(8).ok_or("truncated preamble")?;
    if &magic[..6] != b"\x93NUMPY" {
        return Err("not a .npy file".into());
    }
    let (len, rest) = match magic[6] {
        1 => rest
            .split_at_checked(2)
            .map(|(l, r)| (usize::from(u16::from_le_bytes([l[0], l[1]])), r)),
        2 | 3 => rest.split_at_checked(4).and_then(|(l, r)| {
            let len = u32::from_le_bytes(l.try_into().expect("4 bytes"));
            Some((usize::try_from(len).ok()?, r))
        }),
        v => return Err(format!("unsupported format version {v}")),
    }
    .ok_or("truncated header length")?;
    let (header, data) = rest.split_at_checked(len).ok_or("truncated header")?;
    let header = std::str::from_utf8(header).map_err(|_| "header is not text")?;

    let descr = field(header, "descr")?
        .strip_prefix('\'')
        .and_then(|s| s.split('\'').next())
        .ok_or("descr is not a string")?;
    let width = match descr {
        "<i2" => 2,
        "<i4" => 4,
        "<i8" => 8,
        _ => {
            return Err(format!(
                "dtype {descr} is not a little-endian signed integer"
            ));
        }
    };
    if !field(header, "fortran_order")?.starts_with("False") {
        return Err("Fortran order is not supported".into());
    }
    let shape: Vec<usize> = field(header, "shape")?
        .strip_prefix('(')
        .and_then(|s| s.split(')').next())
        .ok_or("shape is not a tuple")?
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().map_err(|_| format!("bad shape entry {s}")))
        .collect::<Result<_, _>>()?;
    let expected = shape
        .iter()
        .try_fold(width, |acc: usize, &d| acc.checked_mul(d))
        .ok_or("shape is too large")?;
    if data.len() != expected {
        return Err(format!(
            "{} data bytes, shape {shape:?} of {descr} needs {expected}",
            data.len()
        ));
    }
    let values = data
        .chunks_exact(width)
        .map(|c| {
            let mut b = [0u8; 8];
            b[..width].copy_from_slice(c);
            // Sign-extend from the top byte of the narrow value.
            if c[width - 1] & 0x80 != 0 {
                b[width..].fill(0xff);
            }
            i64::from_le_bytes(b)
        })
        .collect();
    Ok(Array { shape, values })
}

/// Text after `'key':` in a header dict, with leading spaces removed.
fn field<'a>(header: &'a str, key: &str) -> Result<&'a str, String> {
    let at = header
        .find(&format!("'{key}':"))
        .ok_or_else(|| format!("header has no {key}"))?;
    Ok(header[at + key.len() + 3..].trim_start())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::parse;

    /// A version 1 `.npy` file holding `values` as `<i2` with `shape`.
    pub(crate) fn npy_i2(shape: &[usize], values: &[i16]) -> Vec<u8> {
        npy("<i2", "False", shape, values)
    }

    fn npy(descr: &str, fortran: &str, shape: &[usize], values: &[i16]) -> Vec<u8> {
        let dims: Vec<String> = shape.iter().map(ToString::to_string).collect();
        let comma = if shape.len() == 1 { "," } else { "" };
        let mut header = format!(
            "{{'descr': '{descr}', 'fortran_order': {fortran}, 'shape': ({}{comma}), }}",
            dims.join(", ")
        );
        while (10 + header.len() + 1) % 64 != 0 {
            header.push(' ');
        }
        header.push('\n');
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend_from_slice(&u16::try_from(header.len()).unwrap().to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        for v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn reads_shape_and_sign_extends_values() {
        let a = parse(&npy_i2(&[2, 2], &[1, -1, 300, 0])).unwrap();
        assert_eq!(a.shape, [2, 2]);
        assert_eq!(a.values, [1, -1, 300, 0]);
        let one = parse(&npy_i2(&[3], &[7, 8, 9])).unwrap();
        assert_eq!(one.shape, [3]);
    }

    #[test]
    fn rejects_data_that_does_not_fill_the_shape() {
        let mut bytes = npy_i2(&[2, 2], &[1, 2, 3, 4]);
        bytes.pop();
        assert!(parse(&bytes).unwrap_err().contains("data bytes"));
    }

    #[test]
    fn rejects_fortran_order_and_float_dtypes() {
        let f = npy("<i2", "True", &[1], &[0]);
        assert!(parse(&f).unwrap_err().contains("Fortran"));
        let d = npy("<f2", "False", &[1], &[0]);
        assert!(parse(&d).unwrap_err().contains("dtype"));
    }
}
