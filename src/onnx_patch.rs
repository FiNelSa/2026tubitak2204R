//! Minimal in-memory edit of an ONNX file, done while loading.
//!
//! The YuNet file fixes its input at 640x640, which ONNX Runtime enforces, so the image-size
//! dimensions are blanked. The SFace file lists every weight as an input, which stops ONNX Runtime
//! from optimising them, so those inputs are dropped.
use anyhow::{Result, anyhow, bail};

struct Field<'a> {
    number: u64,
    raw: &'a [u8],
    /// Set for length-delimited fields.
    body: Option<&'a [u8]>,
}

fn varint(b: &[u8], pos: &mut usize) -> Result<u64> {
    let mut v = 0;
    for shift in (0..64).step_by(7) {
        let byte = *b.get(*pos).ok_or_else(|| anyhow!("bozuk ONNX dosyası"))?;
        *pos += 1;
        v |= ((byte & 0x7f) as u64) << shift;
        if byte < 0x80 {
            return Ok(v);
        }
    }
    bail!("bozuk ONNX dosyası")
}

fn fields(b: &[u8]) -> Result<Vec<Field<'_>>> {
    let (mut pos, mut out) = (0, vec![]);
    while pos < b.len() {
        let start = pos;
        let tag = varint(b, &mut pos)?;
        let mut body = None;
        let len = match tag & 7 {
            0 => {
                varint(b, &mut pos)?;
                0
            }
            1 => 8,
            5 => 4,
            2 => varint(b, &mut pos)? as usize,
            _ => bail!("bozuk ONNX dosyası"),
        };
        let end = pos.checked_add(len).filter(|e| *e <= b.len()).ok_or_else(|| anyhow!("bozuk ONNX dosyası"))?;
        if tag & 7 == 2 {
            body = Some(&b[pos..end]);
        }
        pos = end;
        out.push(Field { number: tag >> 3, raw: &b[start..end], body });
    }
    Ok(out)
}

fn put(out: &mut Vec<u8>, number: u64, body: &[u8]) {
    for mut v in [number << 3 | 2, body.len() as u64] {
        while v >= 0x80 {
            out.push(v as u8 | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }
    out.extend_from_slice(body);
}

/// Rewrites the fields called `number`; `edit` gets the occurrence index and may drop one with None.
fn rewrite(b: &[u8], number: u64, mut edit: impl FnMut(usize, &[u8]) -> Result<Option<Vec<u8>>>) -> Result<Vec<u8>> {
    let (mut out, mut n) = (Vec::with_capacity(b.len()), 0);
    for f in fields(b)? {
        match f.body {
            Some(body) if f.number == number => {
                if let Some(new) = edit(n, body)? {
                    put(&mut out, number, &new);
                }
                n += 1;
            }
            _ => out.extend_from_slice(f.raw),
        }
    }
    Ok(out)
}

/// ValueInfo.type(2).tensor_type(1).shape(2).dim(1): empties the listed dimensions.
fn blank_dims(value: &[u8], dims: &[usize]) -> Result<Vec<u8>> {
    rewrite(value, 2, |_, ty| {
        rewrite(ty, 1, |_, tensor| {
            rewrite(tensor, 2, |_, shape| {
                rewrite(shape, 1, |i, dim| Ok(Some(if dims.contains(&i) { vec![] } else { dim.to_vec() }))).map(Some)
            })
            .map(Some)
        })
        .map(Some)
    })
}

/// Keeps only the graph input called `input`; with `any_size`, frees its height/width.
pub fn patch(model: &[u8], input: &str, any_size: bool) -> Result<Vec<u8>> {
    rewrite(model, 7, |_, graph| {
        let mut g = rewrite(graph, 11, |_, v| {
            let named = fields(v)?.iter().any(|f| f.number == 1 && f.body == Some(input.as_bytes()));
            Ok(match (named, any_size) {
                (false, _) => None,
                (true, true) => Some(blank_dims(v, &[2, 3])?),
                (true, false) => Some(v.to_vec()),
            })
        })?;
        if any_size {
            g = rewrite(&g, 12, |_, v| blank_dims(v, &[1]).map(Some))?;
            g = rewrite(&g, 13, |_, _| Ok(None))?; // stale intermediate shapes
        }
        Ok(Some(g))
    })
}
