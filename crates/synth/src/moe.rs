use crate::{Gguf, TensorType};

/// Parameters of a synthetic MoE model shaped like llama.cpp's tensor conventions.
///
/// Leading blocks `0..dense_leading` get a dense FFN, the rest get a router and
/// stacked expert tensors `[ne0, ne1, experts]`.
#[derive(Debug, Clone)]
pub struct Moe {
    /// Value of `general.architecture` and prefix of the model keys.
    pub arch: String,
    /// Number of transformer blocks.
    pub blocks: u32,
    /// Leading blocks with a dense FFN instead of experts.
    pub dense_leading: u32,
    /// Routed experts per MoE block.
    pub experts: u32,
    /// Experts used per token.
    pub top_k: u32,
    /// Hidden size; must be a multiple of every type's block size.
    pub embd: u32,
    /// Feed-forward size of one expert; must be a multiple of `down`'s block size.
    pub ff: u32,
    /// Store gate and up as one `ffn_gate_up_exps` tensor.
    pub fused_gate_up: bool,
    /// Add a shared expert (`ffn_*_shexp`) to every MoE block.
    pub shared_expert: bool,
    /// Type of gate and up expert tensors.
    pub gate_up: TensorType,
    /// Type of down expert tensors; community quants often use a larger one.
    pub down: TensorType,
}

impl Default for Moe {
    fn default() -> Self {
        Self {
            arch: "qwen3moe".to_owned(),
            blocks: 2,
            dense_leading: 0,
            experts: 8,
            top_k: 2,
            embd: 64,
            ff: 32,
            fused_gate_up: false,
            shared_expert: false,
            gate_up: TensorType::Q8_0,
            down: TensorType::Q8_0,
        }
    }
}

impl Moe {
    /// Builds the file description.
    pub fn gguf(&self) -> Gguf {
        let arch = self.arch.as_str();
        let (embd, ff, n) = (
            u64::from(self.embd),
            u64::from(self.ff),
            u64::from(self.experts),
        );
        let mut g = Gguf::new()
            .kv("general.architecture", arch)
            .kv("general.name", "synthetic")
            .kv(&format!("{arch}.block_count"), self.blocks)
            .kv(&format!("{arch}.embedding_length"), self.embd)
            .kv(&format!("{arch}.expert_feed_forward_length"), self.ff)
            .kv(&format!("{arch}.expert_count"), self.experts)
            .kv(&format!("{arch}.expert_used_count"), self.top_k);
        if self.dense_leading > 0 {
            g = g.kv(
                &format!("{arch}.leading_dense_block_count"),
                self.dense_leading,
            );
        }

        g = g.tensor("token_embd.weight", &[embd, 16], TensorType::F32);
        for b in 0..self.blocks {
            let name = |part: &str| format!("blk.{b}.{part}.weight");
            // Dense FFN and shared expert are the same gate/up/down triple.
            let ffn = |g: Gguf, suffix: &str| {
                g.tensor(
                    &name(&format!("ffn_gate{suffix}")),
                    &[embd, ff],
                    self.gate_up,
                )
                .tensor(&name(&format!("ffn_up{suffix}")), &[embd, ff], self.gate_up)
                .tensor(
                    &name(&format!("ffn_down{suffix}")),
                    &[ff, embd],
                    self.down,
                )
            };
            g = g.tensor(&name("attn_norm"), &[embd], TensorType::F32);
            if b < self.dense_leading {
                g = ffn(g, "");
                continue;
            }
            g = g.tensor(&name("ffn_gate_inp"), &[embd, n], TensorType::F32);
            g = if self.fused_gate_up {
                g.tensor(&name("ffn_gate_up_exps"), &[embd, 2 * ff, n], self.gate_up)
            } else {
                g.tensor(&name("ffn_gate_exps"), &[embd, ff, n], self.gate_up)
                    .tensor(&name("ffn_up_exps"), &[embd, ff, n], self.gate_up)
            };
            g = g.tensor(&name("ffn_down_exps"), &[ff, embd, n], self.down);
            if self.shared_expert {
                g = ffn(g, "_shexp");
            }
        }
        g.tensor("output_norm.weight", &[embd], TensorType::F32)
    }
}
