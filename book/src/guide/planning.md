# Planning placement

## Static plans

```sh
hotset plan --model model.gguf --hw hw.toml --train train.hst \
    --holdout holdout.hst --budget 2560M --planner greedy \
    --fast ram --slow ssd --semantics fetch --out plans/gen0.json
```

A plan chooses which experts live in the fast tier for `--budget` bytes and
is judged on a held-out trace it was not built from. Budgets accept `K`, `M`
and `G` suffixes (powers of 1024) or plain bytes.

| planner | what it pins | use it for |
|---|---|---|
| `greedy` | single experts, by request count in the training trace | the hotset runtime |
| `layers` (default) | whole MoE blocks, chosen exactly by enumerating counts per expert size | llama.cpp's `-ot` placement |

`--semantics` must match the engine that will run the plan: `fetch` for the
hotset runtime, which copies every miss into a slot, and `bypass` (the
default) for llama.cpp with experts split between GPU and CPU, which
computes a miss where it lives.

`plan` prints the predicted tok/s, hit rate and share of the bound on both
traces, next to a baseline that spends the same budget on whole blocks at
the end of the model (`pin blocks N+`, the placement `--n-cpu-moe` gives).
The plan file records the model and hardware fingerprints and the hashes of
both traces, so a plan cannot silently be used with another model.

## Evolved cache plans

```sh
hotset evolve --model model.gguf --hw hw.toml --parent plans/gen0.json \
    --train train.hst --holdout holdout.hst --out plans/gen1.json
hotset lineage plans
```

The child gives each MoE layer its own slots and runs decayed LFU with
selective admission there. A (μ+λ) evolution strategy (8 parents, 32
children per generation, `--generations 40` by default, seeded by `--seed`)
mutates the half-life, the admission ratio and a weight per layer that
splits the parent's budget into whole slots. Fitness is the predicted speed
on the training trace.

The child replaces the parent only if its held-out speed beats the parent's
by more than the calibration band (the low end of its band above the high
end of the parent's), or by anything when the profile is uncalibrated.
Otherwise `evolve` reports no improvement and writes nothing. Each plan
names its parent's file, and `lineage` lists a directory of plans by
generation.

On Qwen3-30B-A3B under a 6 GB memory limit, the evolved plan raised the
measured hit rate from 38.9 % (greedy) to 60.2 % and decode speed from
3.76–3.80 to 3.84–4.47 tokens per second; see [Benchmarks](../benchmarks.md).

## Export to llama.cpp

```sh
hotset plan --model model.gguf --hw hw.toml --train train.hst \
    --holdout holdout.hst --budget 2560M --planner layers \
    --fast gpu --slow ram --semantics bypass --out plans/gpu.json
hotset export plans/gpu.json --model model.gguf --target llama-cpp
hotset export plans/gen0.json --model model.gguf --target pin-list
```

The `gpu` tier is one added to the profile by hand, as
[Hardware profiles](hardware.md) shows. `--target llama-cpp` prints `-ngl all` and one `-ot` override that keeps the
experts of every unpinned block on the CPU, for a stock llama.cpp with a GPU.
With batch-1 decode every MoE block reads `top_k` experts per token, so for
models with equal blocks a `layers` plan is as fast as `--n-cpu-moe` with the
same number of blocks on the GPU; the difference shows with unequal blocks.
`--target pin-list` prints every expert and its tier as JSON for other
engines. llama.cpp computes unpinned experts where they live and cannot
run a cache plan, so `--target llama-cpp` refuses plans made with
`--semantics fetch` and evolved plans; run those with
[`hotset-generate`](running.md).
