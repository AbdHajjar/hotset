# Quick start

This walk-through runs a MoE model that does not fit in RAM with llama.cpp,
keeping the experts your workload uses within a fixed memory budget. It
needs `hotset` built with the `capture` feature and `hotset-generate`; see
[Installation](installation.md).

Steps 2 to 4 also run as one command once you have a trace:

```sh
hotset auto --model model.gguf --trace own.hst --dir /mnt/nvme/hotset
```

`auto` probes the drive holding `--dir`, splits the trace, plans a budget
that fits the memory available now, evolves the plan, writes the pack and
prints the `hotset-generate` command that runs it. The budget leaves room
for the dense weights, staging, 1 GiB for the engine and the KV cache,
which the model's metadata sizes for a 4096-token context; `--context`
sets another, and the printed command passes it as `-c`. If the whole
model fits in memory beside the KV cache and 1 GiB, it plans nothing and prints the stock
command instead: a model that fits runs as fast without hotset. Pass
`--memory 6G` to plan for a container limit or another machine, or
`--budget` to choose the budget yourself. The steps below show what it
does.

## 1. Record how the model routes

Write a few dozen prompts like the ones you will run, one JSON object per
line:

```json
{"prompt": "Explain how a hash map works.", "domain": "code"}
{"prompt": "Summarize the causes of the French Revolution.", "domain": "history"}
```

Let the model answer them and record the experts it selects, then hold out
every fifth prompt of each domain to check the plan on prompts it was not
built from:

```sh
hotset capture --model model.gguf --prompts prompts.jsonl --out own.hst
hotset split own.hst --every 5 --train train.hst --holdout holdout.hst
hotset analyze train.hst
```

`analyze` shows how much each layer reuses its experts. The more skewed the
routing, the more a small budget can hold.

## 2. Measure the disk

Point `probe` at a directory on the drive that will hold the expert pack:

```sh
hotset probe --dir /mnt/nvme --out hw.toml
```

It measures RAM bandwidth and the SSD's direct-read throughput at several
request sizes and queue depths, and writes them to a hardware profile.

## 3. Plan a budget

Choose how many bytes of RAM the experts may use. The budget covers routed
experts only; dense weights, the KV cache and staging come on top. Then
plan, and evolve the plan into a per-layer cache:

```sh
hotset plan --model model.gguf --hw hw.toml --train train.hst \
    --holdout holdout.hst --budget 2560M --planner greedy \
    --fast ram --slow ssd --semantics fetch --out plans/gen0.json
hotset evolve --model model.gguf --hw hw.toml --parent plans/gen0.json \
    --train train.hst --holdout holdout.hst --out plans/gen1.json
```

Both commands print the predicted hit rate and decode speed on the
held-out prompts, next to a baseline that spends the same budget on whole
blocks. `evolve` writes the child plan only if it beats its parent.

## 4. Pack and run

Write the expert pack next to the model, on the drive you probed, and
generate:

```sh
hotset pack --model model.gguf --out /mnt/nvme/model.hspack --verify
hotset-generate -m model.gguf -p "Your prompt" -n 256 \
    --pack /mnt/nvme/model.hspack --plan plans/gen1.json --hw hw.toml \
    --trace run.hst
```

`hotset-generate` warns at load when the plan leaves too little memory for
the rest of the model and names a budget that fits. `--trace` records the
routing of the run, which you can add to the next plan's training trace.

## Choosing a budget

Start from the memory you can give the process, subtract the model's dense
weights (`hotset inspect model.gguf` prints them) and the KV cache, and
leave room for the page cache that serves the dense weights. In the
[benchmarks](benchmarks.md), budgets of 4096M, 2560M and 1600M fit memory
limits of 8, 6 and 5 GB for both gpt-oss-20b and Qwen3-30B-A3B.
