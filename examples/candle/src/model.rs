//! Qwen3-MoE (`qwen3moe` GGUF) decode on candle's CPU kernels, with the
//! routed experts handed in per block by the caller.
//!
//! Written after candle-transformers' `quantized_qwen3_moe`; the routed
//! experts are multiplied in place on the bytes the caller lends, so they
//! can come from hotset's slots without a copy.

use std::fs::File;

use candle_core::quantized::k_quants::{self, BlockQ4K, BlockQ5K, BlockQ6K, BlockQ8_0};
use candle_core::quantized::{GgmlDType, GgmlType, QMatMul, gguf_file};
use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::ops::{rms_norm, softmax_last_dim};
use candle_nn::rotary_emb::rope;

/// `experts(block, ids, f)` calls `f` once per id of `ids`, in order, with
/// the bytes of that expert's gate, up and down projections.
pub type Experts<'a> =
    dyn FnMut(usize, &[u32], &mut dyn FnMut([&[u8]; 3]) -> Result<()>) -> Result<()> + 'a;

struct Attention {
    q: QMatMul,
    k: QMatMul,
    v: QMatMul,
    o: QMatMul,
    q_norm: Tensor,
    k_norm: Tensor,
    cache: Option<(Tensor, Tensor)>,
}

struct Block {
    attn_norm: Tensor,
    attn: Attention,
    ffn_norm: Tensor,
    /// `[experts, hidden]`, as floats.
    router: Tensor,
    /// Gate, up and down of one routed expert.
    experts: [QShape; 3],
}

/// Weights and KV cache of one sequence.
pub struct Model {
    embed: Tensor,
    blocks: Vec<Block>,
    norm: Tensor,
    head: QMatMul,
    cos: Tensor,
    sin: Tensor,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    top_k: usize,
    eps: f64,
}

impl Model {
    /// Loads every tensor but the routed experts from `content`.
    pub fn load(content: &gguf_file::Content, file: &mut File, max_len: usize) -> Result<Self> {
        let dev = &Device::Cpu;
        let meta = |key: &str| {
            content
                .metadata
                .get(&format!("qwen3moe.{key}"))
                .ok_or_else(|| candle_core::Error::Msg(format!("qwen3moe.{key} is missing")))
        };
        let n_head = meta("attention.head_count")?.to_u32()? as usize;
        let n_kv_head = meta("attention.head_count_kv")?.to_u32()? as usize;
        let head_dim = meta("attention.key_length")?.to_u32()? as usize;
        let top_k = meta("expert_used_count")?.to_u32()? as usize;
        let eps = f64::from(meta("attention.layer_norm_rms_epsilon")?.to_f32()?);
        let base = meta("rope.freq_base")?.to_f32()?;
        let n_blocks = meta("block_count")?.to_u32()? as usize;

        let mut q = |name: &str| content.tensor(file, name, dev);
        let mut blocks = Vec::with_capacity(n_blocks);
        for b in 0..n_blocks {
            let p = format!("blk.{b}");
            let mut mm = |n: &str| q(&format!("{p}.{n}.weight")).and_then(QMatMul::from_qtensor);
            let (wq, wk, wv, wo) = (
                mm("attn_q")?,
                mm("attn_k")?,
                mm("attn_v")?,
                mm("attn_output")?,
            );
            let mut f = |n: &str| q(&format!("{p}.{n}.weight"))?.dequantize(dev);
            blocks.push(Block {
                attn_norm: f("attn_norm")?,
                attn: Attention {
                    q: wq,
                    k: wk,
                    v: wv,
                    o: wo,
                    q_norm: f("attn_q_norm")?,
                    k_norm: f("attn_k_norm")?,
                    cache: None,
                },
                ffn_norm: f("ffn_norm")?,
                router: f("ffn_gate_inp")?,
                experts: [
                    QShape::of(content, &format!("{p}.ffn_gate_exps.weight"))?,
                    QShape::of(content, &format!("{p}.ffn_up_exps.weight"))?,
                    QShape::of(content, &format!("{p}.ffn_down_exps.weight"))?,
                ],
            });
        }
        let inv: Vec<f32> = (0..head_dim / 2)
            .map(|i| 1.0 / base.powf(2.0 * i as f32 / head_dim as f32))
            .collect();
        let inv = Tensor::new(inv, dev)?.reshape((1, head_dim / 2))?;
        let pos = Tensor::arange(0u32, max_len as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_len, 1))?;
        let angles = pos.broadcast_mul(&inv)?;
        Ok(Self {
            embed: q("token_embd.weight")?.dequantize(dev)?,
            norm: q("output_norm.weight")?.dequantize(dev)?,
            head: QMatMul::from_qtensor(q("output.weight")?)?,
            blocks,
            cos: angles.cos()?,
            sin: angles.sin()?,
            n_head,
            n_kv_head,
            head_dim,
            top_k,
            eps,
        })
    }

    /// Runs `tokens` at positions `pos..` and returns the next token's
    /// logits. `experts` lends the routed experts of each block, asked for
    /// with distinct, ascending ids.
    pub fn forward(
        &mut self,
        tokens: &[u32],
        pos: usize,
        experts: &mut Experts<'_>,
    ) -> Result<Tensor> {
        let dev = &Device::Cpu;
        let t = tokens.len();
        let mut x = self.embed.index_select(&Tensor::new(tokens, dev)?, 0)?;
        let cos = self.cos.narrow(0, pos, t)?;
        let sin = self.sin.narrow(0, pos, t)?;
        for b in 0..self.blocks.len() {
            let h = rms_norm(&x, &self.blocks[b].attn_norm, self.eps as f32)?;
            let h = self.attention(b, &h, pos, &cos, &sin)?;
            x = (x + h)?;
            let h = rms_norm(&x, &self.blocks[b].ffn_norm, self.eps as f32)?;
            let h = self.moe(b, &h, experts)?;
            x = (x + h)?;
        }
        let last = rms_norm(&x.narrow(0, t - 1, 1)?, &self.norm, self.eps as f32)?;
        self.head.forward(&last)?.squeeze(0)
    }

    fn attention(
        &mut self,
        b: usize,
        x: &Tensor,
        pos: usize,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let (t, hd, eps) = (x.dim(0)?, self.head_dim, self.eps as f32);
        let a = &mut self.blocks[b].attn;
        // [t, heads, hd] -> per-head norm -> [1, heads, t, hd] with rope.
        let heads = |w: &QMatMul, n: usize, norm: Option<&Tensor>| -> Result<Tensor> {
            let y = w.forward(x)?.reshape((t, n, hd))?;
            let y = match norm {
                Some(n) => rms_norm(&y.contiguous()?, n, eps)?,
                None => y,
            };
            y.transpose(0, 1)?.contiguous()?.unsqueeze(0)
        };
        let q = rope(&heads(&a.q, self.n_head, Some(&a.q_norm))?, cos, sin)?;
        let k = rope(&heads(&a.k, self.n_kv_head, Some(&a.k_norm))?, cos, sin)?;
        let v = heads(&a.v, self.n_kv_head, None)?;
        let (k, v) = match &a.cache {
            Some((pk, pv)) => (Tensor::cat(&[pk, &k], 2)?, Tensor::cat(&[pv, &v], 2)?),
            None => (k, v),
        };
        a.cache = Some((k.clone(), v.clone()));
        let total = k.dim(2)?;
        let rep = self.n_head / self.n_kv_head;
        let expand = |y: Tensor| -> Result<Tensor> {
            y.unsqueeze(2)?
                .expand((1, self.n_kv_head, rep, total, hd))?
                .reshape((1, self.n_head, total, hd))
        };
        let (k, v) = (expand(k)?, expand(v)?);
        let mut att = (q.matmul(&k.t()?.contiguous()?)? / (hd as f64).sqrt())?;
        if t > 1 {
            let mask: Vec<f32> = (0..t)
                .flat_map(|i| {
                    (0..total).map(move |j| if j > pos + i { f32::NEG_INFINITY } else { 0.0 })
                })
                .collect();
            att = att.broadcast_add(&Tensor::from_vec(mask, (t, total), x.device())?)?;
        }
        let y = softmax_last_dim(&att)?.matmul(&v)?;
        let y = y
            .squeeze(0)?
            .transpose(0, 1)?
            .reshape((t, self.n_head * hd))?;
        a.o.forward(&y)
    }

    fn moe(&self, b: usize, x: &Tensor, experts: &mut Experts<'_>) -> Result<Tensor> {
        let probs: Vec<Vec<f32>> =
            softmax_last_dim(&x.matmul(&self.blocks[b].router.t()?)?)?.to_vec2()?;
        // Per token: the top-k experts and their weights, renormalised.
        let routed: Vec<Vec<(u32, f32)>> = probs
            .iter()
            .map(|p| {
                let mut ids: Vec<u32> = (0..p.len() as u32).collect();
                ids.sort_by(|&i, &j| p[j as usize].total_cmp(&p[i as usize]));
                ids.truncate(self.top_k);
                let sum: f32 = ids.iter().map(|&i| p[i as usize]).sum();
                ids.into_iter().map(|i| (i, p[i as usize] / sum)).collect()
            })
            .collect();
        let mut ids: Vec<u32> = routed.iter().flatten().map(|&(i, _)| i).collect();
        ids.sort_unstable();
        ids.dedup();
        let (m, hidden) = x.dims2()?;
        let xs: Vec<f32> = x.flatten_all()?.to_vec1()?;
        let mut out = vec![0f32; m * hidden];
        let [gs, us, ds] = &self.blocks[b].experts;
        let mut next = ids.iter();
        experts(b, &ids, &mut |[g, u, d]| {
            let id = *next.next().expect("one call per id");
            let (rows, scale): (Vec<usize>, Vec<f32>) = routed
                .iter()
                .enumerate()
                .filter_map(|(r, e)| e.iter().find(|&&(i, _)| i == id).map(|&(_, w)| (r, w)))
                .unzip();
            let n = rows.len();
            let lhs: Vec<f32> = rows
                .iter()
                .flat_map(|&r| &xs[r * hidden..(r + 1) * hidden])
                .copied()
                .collect();
            let mut gate = vec![0f32; n * gs.rows()];
            let mut up = vec![0f32; n * us.rows()];
            gs.matmul(g, n, &lhs, &mut gate)?;
            us.matmul(u, n, &lhs, &mut up)?;
            // silu(gate) * up, as candle's `silu` computes it.
            for (g, u) in gate.iter_mut().zip(&up) {
                *g = *g / (1.0 + (-*g).exp()) * u;
            }
            let mut y = vec![0f32; n * ds.rows()];
            ds.matmul(d, n, &gate, &mut y)?;
            for (&r, (&s, y)) in rows.iter().zip(scale.iter().zip(y.chunks(hidden))) {
                for (o, y) in out[r * hidden..(r + 1) * hidden].iter_mut().zip(y) {
                    *o += s * y;
                }
            }
            Ok(())
        })?;
        Tensor::from_vec(out, (m, hidden), x.device())
    }
}

/// Type and `[out, in]` shape of one expert projection.
#[derive(Debug, Clone)]
struct QShape {
    /// Quantization type.
    dtype: GgmlDType,
    /// Rows, then columns.
    dims: Vec<usize>,
}

impl QShape {
    fn rows(&self) -> usize {
        self.dims[0]
    }

    /// `dst = lhs · selfᵀ` for `m` rows of `lhs`, on the projection's bytes
    /// as stored: candle's k-quant kernels without its repacking, which
    /// would copy every expert on every use.
    fn matmul(&self, bytes: &[u8], m: usize, lhs: &[f32], dst: &mut [f32]) -> Result<()> {
        let (n, k) = (self.dims[0], self.dims[1]);
        let len = n * k / self.dtype.block_size() * self.dtype.type_size();
        if bytes.len() != len {
            candle_core::bail!("an expert of {len} bytes came as {}", bytes.len());
        }
        let mkn = (m, k, n);
        match self.dtype {
            GgmlDType::Q4K => k_quants::matmul(mkn, lhs, blocks::<BlockQ4K>(bytes)?, dst),
            GgmlDType::Q5K => k_quants::matmul(mkn, lhs, blocks::<BlockQ5K>(bytes)?, dst),
            GgmlDType::Q6K => k_quants::matmul(mkn, lhs, blocks::<BlockQ6K>(bytes)?, dst),
            GgmlDType::Q8_0 => k_quants::matmul(mkn, lhs, blocks::<BlockQ8_0>(bytes)?, dst),
            t => candle_core::bail!("experts of type {t:?} are not supported"),
        }
    }

    /// The shape of one expert of the stacked tensor `name`.
    fn of(content: &gguf_file::Content, name: &str) -> Result<Self> {
        let info = content
            .tensor_infos
            .get(name)
            .ok_or_else(|| candle_core::Error::Msg(format!("{name} is missing")))?;
        Ok(Self {
            dtype: info.ggml_dtype,
            dims: info.shape.dims()[1..].to_vec(),
        })
    }
}

/// Views `bytes` as GGML blocks without a copy.
fn blocks<T: GgmlType>(bytes: &[u8]) -> Result<&[T]> {
    let size = std::mem::size_of::<T>();
    if !bytes.len().is_multiple_of(size) || !bytes.as_ptr().cast::<T>().is_aligned() {
        candle_core::bail!("expert bytes are not whole, aligned blocks");
    }
    // SAFETY: length and alignment are checked; the block types are
    // `repr(C)` structs of integers and f16, valid for any bit pattern.
    Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast(), bytes.len() / size) })
}
