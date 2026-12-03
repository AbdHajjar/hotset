use hotset_trace::{LayerMeta, Phase, Tokens};

use crate::Error;

/// Tokens of one micro-batch, in the order llama.cpp computed them.
#[derive(Debug, Clone, Copy)]
pub struct Batch {
    /// Sequence the tokens belong to.
    pub seq: u32,
    /// Position of the first token.
    pub pos: u32,
    /// Number of tokens.
    pub len: usize,
    /// Prefill or decode.
    pub phase: Phase,
    /// Scheduling step shared by the tokens.
    pub ubatch: u32,
}

/// Gathers the expert ids of one micro-batch from llama.cpp's top-k nodes and
/// checks that every MoE layer routed every token exactly once.
#[derive(Debug)]
pub struct Collector {
    node: String,
    /// Traced layer of each block, `None` for blocks without routed experts.
    layer_of_block: Vec<Option<usize>>,
    layers: Vec<LayerMeta>,
    /// Ids of the current micro-batch per layer, token-major.
    step: Vec<Option<Vec<u16>>>,
}

impl Collector {
    /// A collector for `layers`, observing nodes named `{node}-{block}`.
    pub fn new(layers: &[LayerMeta], node: &str) -> Self {
        let blocks = layers.iter().map(|l| l.block as usize + 1).max();
        let mut layer_of_block = vec![None; blocks.unwrap_or(0)];
        for (i, l) in layers.iter().enumerate() {
            layer_of_block[l.block as usize] = Some(i);
        }
        Self {
            node: format!("{node}-"),
            layer_of_block,
            layers: layers.to_vec(),
            step: vec![None; layers.len()],
        }
    }

    /// True for nodes whose output the collector needs.
    pub fn wants(&self, name: &str) -> bool {
        self.block(name).is_some()
    }

    fn block(&self, name: &str) -> Option<u32> {
        name.strip_prefix(&self.node)?.parse().ok()
    }

    /// Records a top-k node: `rows` tokens of `k` native-endian `i32` ids,
    /// `row_stride` bytes apart in `bytes`.
    pub fn record(
        &mut self,
        name: &str,
        k: usize,
        rows: usize,
        row_stride: usize,
        bytes: &[u8],
    ) -> Result<(), Error> {
        let block = self
            .block(name)
            .ok_or_else(|| Error::Events(format!("{name} is not a routing node")))?;
        let layer = self
            .layer_of_block
            .get(block as usize)
            .copied()
            .flatten()
            .ok_or_else(|| {
                Error::Events(format!(
                    "block {block} routes tokens but has no routed experts in the GGUF layout"
                ))
            })?;
        let meta = self.layers[layer];
        if k != meta.top_k as usize {
            return Err(Error::Events(format!(
                "block {block} selected {k} experts per token, the model's top_k is {}",
                meta.top_k
            )));
        }
        if self.step[layer].is_some() {
            return Err(Error::Events(format!(
                "block {block} routed twice in one micro-batch"
            )));
        }
        let mut ids = Vec::with_capacity(rows * k);
        for row in 0..rows {
            let start = row * row_stride;
            let row = bytes
                .get(start..start + 4 * k)
                .ok_or_else(|| Error::Events(format!("{name} holds fewer bytes than its shape")))?;
            let first = ids.len();
            for id in row.chunks_exact(4) {
                let id = i32::from_ne_bytes(id.try_into().expect("chunks of four bytes"));
                match u16::try_from(id) {
                    Ok(id) if u32::from(id) < meta.experts => ids.push(id),
                    _ => {
                        return Err(Error::Events(format!(
                            "block {block} selected expert {id} of {}",
                            meta.experts
                        )));
                    }
                }
            }
            let picked = &ids[first..];
            if (1..picked.len()).any(|i| picked[..i].contains(&picked[i])) {
                return Err(Error::Events(format!(
                    "block {block} selected an expert twice for one token: {picked:?}"
                )));
            }
        }
        self.step[layer] = Some(ids);
        Ok(())
    }

    /// Ends the micro-batch `batch`: checks that each MoE layer reported one
    /// row per token and appends the tokens to `out`.
    pub fn finish(&mut self, batch: Batch, out: &mut Tokens) -> Result<(), Error> {
        let step: Vec<Option<Vec<u16>>> =
            std::mem::replace(&mut self.step, vec![None; self.layers.len()]);
        let mut ids = Vec::with_capacity(step.len());
        for (meta, layer) in self.layers.iter().zip(step) {
            let layer = layer.ok_or_else(|| {
                Error::Events(format!(
                    "block {} reported no routing for a micro-batch of {} tokens",
                    meta.block, batch.len
                ))
            })?;
            let rows = layer.len() / meta.top_k as usize;
            if rows != batch.len {
                return Err(Error::Events(format!(
                    "block {} routed {rows} tokens of a micro-batch of {}",
                    meta.block, batch.len
                )));
            }
            ids.push(layer);
        }
        for t in 0..batch.len {
            let pos = u32::try_from(t).ok().and_then(|t| batch.pos.checked_add(t));
            let pos = pos.ok_or_else(|| Error::Events("position overflows u32".into()))?;
            out.push(
                batch.seq,
                pos,
                batch.phase,
                batch.ubatch,
                self.layers.iter().zip(&ids).map(|(meta, layer)| {
                    let k = meta.top_k as usize;
                    &layer[t * k..(t + 1) * k]
                }),
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layers() -> Vec<LayerMeta> {
        vec![
            LayerMeta {
                block: 1,
                experts: 8,
                top_k: 2,
            },
            LayerMeta {
                block: 3,
                experts: 8,
                top_k: 2,
            },
        ]
    }

    /// `rows` of ids laid out with `stride` ids per row, as in an argsort view.
    fn bytes(rows: &[[i32; 2]], stride: usize) -> Vec<u8> {
        let mut out = vec![0u8; rows.len() * stride * 4];
        for (r, row) in rows.iter().enumerate() {
            for (i, id) in row.iter().enumerate() {
                out[(r * stride + i) * 4..][..4].copy_from_slice(&id.to_ne_bytes());
            }
        }
        out
    }

    fn batch(len: usize) -> Batch {
        Batch {
            seq: 0,
            pos: 5,
            len,
            phase: Phase::Prefill,
            ubatch: 2,
        }
    }

    #[test]
    fn strided_rows_become_tokens_in_layer_order() {
        let mut c = Collector::new(&layers(), "ffn_moe_topk");
        assert!(c.wants("ffn_moe_topk-3"));
        assert!(!c.wants("ffn_moe_argsort-3"));
        c.record("ffn_moe_topk-1", 2, 2, 32, &bytes(&[[7, 0], [1, 2]], 8))
            .unwrap();
        c.record("ffn_moe_topk-3", 2, 2, 8, &bytes(&[[3, 4], [5, 6]], 2))
            .unwrap();
        let mut out = Tokens::new(2);
        c.finish(batch(2), &mut out).unwrap();
        assert_eq!(out.pos, [5, 6]);
        assert_eq!(out.ubatch, [2, 2]);
        assert_eq!(out.experts, [vec![7, 0, 1, 2], vec![3, 4, 5, 6]]);
    }

    #[test]
    fn a_missing_layer_fails_the_event_count_check() {
        let mut c = Collector::new(&layers(), "ffn_moe_topk");
        c.record("ffn_moe_topk-1", 2, 1, 8, &bytes(&[[0, 1]], 2))
            .unwrap();
        let err = c.finish(batch(1), &mut Tokens::new(2)).unwrap_err();
        assert!(
            err.to_string().contains("block 3 reported no routing"),
            "{err}"
        );
    }

    #[test]
    fn a_layer_with_fewer_rows_than_tokens_fails() {
        let mut c = Collector::new(&layers(), "ffn_moe_topk");
        for name in ["ffn_moe_topk-1", "ffn_moe_topk-3"] {
            c.record(name, 2, 1, 8, &bytes(&[[0, 1]], 2)).unwrap();
        }
        let err = c.finish(batch(2), &mut Tokens::new(2)).unwrap_err();
        assert!(
            err.to_string()
                .contains("routed 1 tokens of a micro-batch of 2"),
            "{err}"
        );
    }

    #[test]
    fn a_layer_routed_twice_fails() {
        let mut c = Collector::new(&layers(), "ffn_moe_topk");
        let row = bytes(&[[0, 1]], 2);
        c.record("ffn_moe_topk-1", 2, 1, 8, &row).unwrap();
        let err = c.record("ffn_moe_topk-1", 2, 1, 8, &row).unwrap_err();
        assert!(err.to_string().contains("twice"), "{err}");
    }

    #[test]
    fn routing_outside_the_layout_fails() {
        let mut c = Collector::new(&layers(), "ffn_moe_topk");
        let row = bytes(&[[0, 1]], 2);
        let err = c.record("ffn_moe_topk-2", 2, 1, 8, &row).unwrap_err();
        assert!(err.to_string().contains("block 2"), "{err}");
        let err = c
            .record("ffn_moe_topk-1", 2, 1, 8, &bytes(&[[0, 8]], 2))
            .unwrap_err();
        assert!(err.to_string().contains("expert 8 of 8"), "{err}");
        let err = c.record("ffn_moe_topk-1", 3, 1, 12, &row).unwrap_err();
        assert!(err.to_string().contains("top_k is 2"), "{err}");
    }

    #[test]
    fn an_expert_selected_twice_for_one_token_fails() {
        let mut c = Collector::new(&layers(), "ffn_moe_topk");
        let err = c
            .record("ffn_moe_topk-1", 2, 2, 8, &bytes(&[[0, 1], [4, 4]], 2))
            .unwrap_err();
        assert!(err.to_string().contains("expert twice"), "{err}");
    }

    #[test]
    fn finish_starts_a_fresh_micro_batch() {
        let mut c = Collector::new(&layers(), "ffn_moe_topk");
        let row = bytes(&[[0, 1]], 2);
        for name in ["ffn_moe_topk-1", "ffn_moe_topk-3"] {
            c.record(name, 2, 1, 8, &row).unwrap();
        }
        let mut out = Tokens::new(2);
        c.finish(batch(1), &mut out).unwrap();
        assert!(c.finish(batch(1), &mut out).is_err());
        assert_eq!(out.len(), 1);
    }
}
