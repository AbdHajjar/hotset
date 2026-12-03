//! Greedy decode of a Qwen3-MoE GGUF on candle. With `--pack` and `--plan`
//! the routed experts come from hotset's slots; without, straight from the
//! memory-mapped model file. Both runs compute the same way, so their
//! tokens can be compared one for one.
//!
//! ```text
//! hotset-candle --model qwen3-30b-a3b.gguf --tokenizer tokenizer.json \
//!     --prompt "Explain how a hash map works." -n 64 -o tokens.txt \
//!     [--pack qwen.hspack --plan plan.json [--hw hw.toml]]
//! ```

mod model;

use std::fs::File;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, bail};
use candle_core::quantized::gguf_file;
use hotset_hw::{Backend, Profile};
use hotset_model::{ModelLayout, PartKind, map_model};
use hotset_plan::Plan;
use hotset_runtime::{Runtime, fastest_backend};
use memmap2::Mmap;
use model::Model;

const KINDS: [PartKind; 3] = [PartKind::Gate, PartKind::Up, PartKind::Down];

/// Where the routed experts come from.
enum Source {
    /// The model file; `[file, offset of expert 0, stride]` per projection.
    File(Vec<Mmap>, Vec<[(usize, usize, usize); 3]>),
    /// hotset's slots; `[offset, len]` of each projection in an expert.
    Slots(Box<Runtime>, Vec<[(usize, usize); 3]>),
}

impl Source {
    /// Calls `f` with the gate, up and down bytes of each expert `ids` of
    /// MoE layer `layer`, in order.
    fn experts(
        &mut self,
        layer: usize,
        ids: &[u32],
        f: &mut dyn FnMut([&[u8]; 3]) -> candle_core::Result<()>,
    ) -> candle_core::Result<()> {
        match self {
            Source::File(maps, parts) => ids.iter().try_for_each(|&id| {
                f(parts[layer].map(|(file, first, stride)| {
                    let at = first + id as usize * stride;
                    &maps[file][at..at + stride]
                }))
            }),
            Source::Slots(runtime, parts) => {
                let bytes = runtime
                    .request(layer, ids)
                    .map_err(candle_core::Error::wrap)?;
                bytes
                    .iter()
                    .try_for_each(|b| f(parts[layer].map(|(at, len)| &b[at..at + len])))
            }
        }
    }
}

struct Args {
    model: PathBuf,
    tokenizer: PathBuf,
    prompt: String,
    n: usize,
    out: Option<PathBuf>,
    pack: Option<PathBuf>,
    plan: Option<PathBuf>,
    hw: Option<PathBuf>,
}

fn args() -> anyhow::Result<Args> {
    let mut a = Args {
        model: PathBuf::new(),
        tokenizer: PathBuf::new(),
        prompt: "Explain how a hash map works.".into(),
        n: 64,
        out: None,
        pack: None,
        plan: None,
        hw: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().with_context(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--model" => a.model = value()?.into(),
            "--tokenizer" => a.tokenizer = value()?.into(),
            "--prompt" => a.prompt = value()?,
            "-n" => a.n = value()?.parse()?,
            "-o" => a.out = Some(value()?.into()),
            "--pack" => a.pack = Some(value()?.into()),
            "--plan" => a.plan = Some(value()?.into()),
            "--hw" => a.hw = Some(value()?.into()),
            _ => bail!("unknown argument {flag}"),
        }
    }
    if a.model.as_os_str().is_empty()
        || a.tokenizer.as_os_str().is_empty()
        || a.pack.is_some() != a.plan.is_some()
    {
        bail!(
            "usage: hotset-candle --model MODEL --tokenizer TOKENIZER.json [--prompt P] [-n N] [-o TOKENS] \
             [--pack PACK --plan PLAN [--hw HW]]"
        );
    }
    Ok(a)
}

/// Opens hotset's runtime with the plan's placement, as `hotset_open` does.
fn open_slots(
    layout: &ModelLayout,
    pack: &Path,
    plan: &Path,
    hw: Option<&Path>,
) -> anyhow::Result<Source> {
    const DEPTH: usize = 16;
    let plan = Plan::read(plan)?;
    let placement = plan.placement(layout)?;
    let backend = match hw {
        Some(hw) => {
            let profile = Profile::load(hw)?;
            let tier = profile
                .tier("ssd")
                .context("the hardware profile has no `ssd` tier")?;
            fastest_backend(layout, tier, pack, DEPTH)
        }
        None => Backend::Threads,
    };
    let runtime = Runtime::open_model(
        layout,
        pack,
        placement.policy(),
        &placement.slots(),
        backend,
        DEPTH,
    )?;
    let parts = runtime
        .pack()
        .layers
        .iter()
        .map(|l| {
            KINDS.map(|k| {
                let p = l
                    .parts
                    .iter()
                    .find(|p| p.kind == k)
                    .expect("checked against the model");
                (p.offset as usize, p.len as usize)
            })
        })
        .collect();
    Ok(Source::Slots(Box::new(runtime), parts))
}

fn main() -> anyhow::Result<()> {
    let a = args()?;
    let layout = ModelLayout::open(&a.model)?;
    if layout.arch != "qwen3moe" {
        bail!(
            "{} is a {} model; this example runs qwen3moe",
            a.model.display(),
            layout.arch
        );
    }
    let mut layer_of_block = vec![usize::MAX; layout.n_blocks as usize];
    for (l, layer) in layout.moe_layers.iter().enumerate() {
        if KINDS
            .iter()
            .any(|k| !layer.parts.iter().any(|p| p.kind == *k))
        {
            bail!(
                "block {} has no separate gate, up and down experts",
                layer.block
            );
        }
        layer_of_block[layer.block as usize] = l;
    }

    let mut file = File::open(&a.model)?;
    let content = gguf_file::Content::read(&mut file)?;
    let tokenizer = tokenizers::Tokenizer::from_file(&a.tokenizer).map_err(anyhow::Error::msg)?;
    let chat = format!(
        "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
        a.prompt
    );
    let prompt = tokenizer
        .encode(chat, false)
        .map_err(anyhow::Error::msg)?
        .get_ids()
        .to_vec();
    let mut model = Model::load(&content, &mut file, prompt.len() + a.n)?;

    let mut source = match (&a.pack, &a.plan) {
        (Some(pack), Some(plan)) => open_slots(&layout, pack, plan, a.hw.as_deref())?,
        _ => {
            let parts = layout
                .moe_layers
                .iter()
                .map(|l| {
                    KINDS.map(|k| {
                        let p = l.parts.iter().find(|p| p.kind == k).expect("checked above");
                        (
                            p.file as usize,
                            p.tensor_offset as usize,
                            p.expert_stride as usize,
                        )
                    })
                })
                .collect();
            Source::File(map_model(&a.model)?, parts)
        }
    };
    let mut experts = |block: usize, ids: &[u32], f: &mut dyn FnMut([&[u8]; 3]) -> _| {
        source.experts(layer_of_block[block], ids, f)
    };

    let start = Instant::now();
    let mut out = Vec::with_capacity(a.n);
    let mut next = model
        .forward(&prompt, 0, &mut experts)?
        .argmax(0)?
        .to_scalar::<u32>()?;
    let prefill = start.elapsed().as_secs_f64();
    let decode = Instant::now();
    out.push(next);
    while out.len() < a.n {
        let pos = prompt.len() + out.len() - 1;
        next = model
            .forward(&[next], pos, &mut experts)?
            .argmax(0)?
            .to_scalar::<u32>()?;
        out.push(next);
    }
    let decode = decode.elapsed().as_secs_f64();
    drop(experts);

    eprintln!(
        "{}",
        tokenizer.decode(&out, false).map_err(anyhow::Error::msg)?
    );
    if let Some(path) = &a.out {
        let lines: String = out.iter().map(|t| format!("{t}\n")).collect();
        std::fs::write(path, lines)?;
    }
    let (mode, stats) = match &source {
        Source::File(..) => ("file", String::new()),
        Source::Slots(runtime, _) => {
            let s = runtime.stats();
            let sum = |f: fn(&hotset_runtime::LayerStats) -> f64| s.iter().map(f).sum::<f64>();
            (
                "slots",
                format!(
                    ",\n  \"hits\": {},\n  \"misses\": {},\n  \"bytes_read\": {},\n  \"read_seconds\": {:.3}",
                    sum(|l| l.hits as f64),
                    sum(|l| l.misses as f64),
                    sum(|l| l.bytes_read as f64),
                    sum(|l| l.read_seconds)
                ),
            )
        }
    };
    println!(
        "{{\n  \"mode\": \"{mode}\",\n  \"prompt_tokens\": {},\n  \"tokens\": {},\n  \"prefill_seconds\": {prefill:.3},\n  \
         \"decode_tokens_per_second\": {:.3}{stats}\n}}",
        prompt.len(),
        out.len(),
        (out.len() - 1) as f64 / decode,
    );
    Ok(())
}
