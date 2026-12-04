use std::fs::OpenOptions;
use std::io::Write as _;
use std::path::PathBuf;

use anyhow::Context as _;
use hotset_capture::{Mode, Options, PromptSet};
use hotset_trace::hst;

/// Arguments of `hotset capture`.
#[derive(clap::Args)]
pub struct Args {
    /// GGUF model; for split models, the `*-00001-of-*.gguf` file.
    #[arg(long)]
    model: PathBuf,
    /// JSONL prompt set: `{"prompt": ..., "domain": ..., "answer": ...}` per line.
    #[arg(long, required_unless_present = "dump_node_names")]
    prompts: Option<PathBuf>,
    /// Output `.hst` file.
    #[arg(long, required_unless_present = "dump_node_names")]
    out: Option<PathBuf>,
    /// Sample answers at `--temp` instead of decoding greedily.
    #[arg(long)]
    sampled: bool,
    /// Sampling temperature.
    #[arg(long, default_value_t = 0.8, requires = "sampled")]
    temp: f32,
    /// Sampling seed.
    #[arg(long, default_value_t = 0, requires = "sampled")]
    seed: u32,
    /// Feed each prompt's `answer` instead of generating; overstates cache
    /// hit rates.
    #[arg(long, conflicts_with = "sampled")]
    teacher_forced: bool,
    /// Decode tokens per prompt, generated or forced.
    #[arg(long, value_name = "N", default_value_t = 256)]
    max_tokens: usize,
    /// Context length in tokens.
    #[arg(long, default_value_t = 4096)]
    ctx: u32,
    /// CPU threads; half the logical cores if omitted.
    #[arg(long)]
    threads: Option<u32>,
    /// Print the graph node names of one decoded token and exit; used to add
    /// an architecture's routing node.
    #[arg(long)]
    dump_node_names: bool,
}

pub fn run(args: Args) -> anyhow::Result<()> {
    if args.dump_node_names {
        let names = hotset_capture::node_names(&args.model)?;
        let mut out = std::io::stdout().lock();
        for name in names {
            writeln!(out, "{name}")?;
        }
        return Ok(());
    }
    let (Some(prompts_path), Some(out)) = (args.prompts, args.out) else {
        unreachable!("clap requires --prompts and --out without --dump-node-names");
    };
    let prompts = PromptSet::read(&prompts_path)?;
    let total = prompts.prompts.len();
    let mode = if args.teacher_forced {
        eprintln!(
            "warning: teacher-forced traces route reference answers, not the model's own; \
             simulated hit rates come out too high"
        );
        Mode::TeacherForced
    } else if args.sampled {
        Mode::Sampled {
            temp: args.temp,
            seed: args.seed,
        }
    } else {
        Mode::Greedy
    };
    // ggml's spinning thread barriers stall when threads outnumber free cores
    // (32 threads on 16 SMT cores ran 17x slower), so default to physical cores.
    // shortcut: assumes two-way SMT; pass --threads on machines without it.
    let threads = args.threads.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map_or(1, |n| u32::try_from(n.get() / 2).unwrap_or(1).max(1))
    });
    let source = prompts_path.file_name().map_or_else(
        || prompts_path.display().to_string(),
        |n| n.to_string_lossy().into_owned(),
    );
    let opts = Options {
        model: args.model,
        prompts,
        source: format!("hotset capture {source}"),
        mode,
        max_tokens: args.max_tokens,
        ctx: args.ctx,
        threads,
    };
    // Open the output before hours of capture rather than failing after them;
    // the handle closes at once so the final write can rename over it. A
    // foreign `<out>.tmp` still fails only at that write, keeping the old trace.
    let existed = out.exists();
    OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(&out)
        .with_context(|| format!("opening {}", out.display()))?;
    let result = hotset_capture::capture(&opts, |done, tokens| {
        eprintln!("prompt {done}/{total}: {tokens} tokens recorded");
    })
    .map_err(anyhow::Error::from)
    .and_then(|trace| {
        // Keeps an existing trace until the new one is complete.
        hst::write(&out, &trace)?;
        Ok(trace)
    });
    let trace = match result {
        Ok(trace) => trace,
        Err(e) => {
            if !existed {
                // Best effort: the capture error is the one worth reporting.
                let _ = std::fs::remove_file(&out);
            }
            return Err(e.context(format!("capturing to {}", out.display())));
        }
    };
    println!(
        "{} tokens of {} sequences written to {}",
        trace.tokens.len(),
        trace.meta.sequences.len(),
        out.display()
    );
    Ok(())
}
