# Recording routing traces

## Inspect the model

```sh
hotset inspect model.gguf
hotset inspect model-00001-of-00003.gguf --json
```

`inspect` reads a GGUF model, split or not, and prints, per block with
experts, the expert count, `top_k`, the byte size of one expert and the type
of each expert tensor, plus the dense bytes and the expert size classes.
Only file headers are read unless `--full-hash` is given.

## Capture with llama.cpp

`hotset capture` (built with the `capture` feature) lets the model answer
each prompt of a JSONL prompt set and records the experts every MoE layer
selects:

```sh
hotset capture --model model.gguf --prompts prompts.jsonl --out own.hst
hotset capture --model model.gguf --prompts prompts.jsonl --out s.hst \
    --sampled --temp 0.8 --seed 7 --max-tokens 64
```

Each line of the prompt set is `{"prompt": ..., "domain": ...}`. The domain
groups prompts for `split`. Answers are decoded greedily unless `--sampled`
is given. `--teacher-forced` feeds each line's `answer` field instead of
generating, which is faster but overstates hit rates, because a model
routes differently on text it did not write.

The capture reads the expert ids of each MoE layer's `ffn_moe_topk` node and
aborts if a layer did not route every token of a micro-batch exactly once.
It runs on the CPU with the llama.cpp version pinned by `llama-cpp-sys-2`
(`d8123504`). `--dump-node-names` prints the graph node names of one decoded
token, which helps add architectures whose graphs name the node
differently. Every token requests logits, because some architectures drop
rows without output before the last layer's experts; with gpt-oss's
201k-token vocabulary that is about 412 MB of logits for a 512-token
micro-batch.

## Import traces from other tools

```sh
hotset import --from mosl traces/gpt-oss-20b --tokens tok_gpt-oss-20b.jsonl \
    --model gpt-oss-20b.gguf --out oss.hst
hotset import --from cachelab run1.jsonl run2.jsonl --model model.gguf --out c.hst
hotset import --from megatron router_trace_rank0.jsonl --model model.gguf --out g.hst
```

Supported sources are [moe-speed-of-light](https://github.com/harshithkantamneni/moe-speed-of-light)
traces (`mosl`), [moe-cache-lab](https://github.com/dutch1710/moe-cache-lab)
JSONL (`cachelab`) and Megatron-Core router traces (`megatron`). Every
import is checked against the model: its fingerprint, its MoE blocks,
expert ids and `top_k` must match.

## Analyze, split and merge

```sh
hotset analyze oss.hst
hotset split oss.hst --every 5 --train train.hst --holdout holdout.hst
hotset merge a.hst b.hst c.hst --out all.hst
hotset export-jsonl oss.hst --out oss.jsonl
```

`analyze` reports, per layer and over decode tokens, how often a selected
expert was already selected by the same sequence within the previous 1, 4,
16 and 64 tokens, the share of selections that go to the most used tenth of
the experts, and the normalized entropy of expert use. High reuse and high
concentration mean a small budget can hold most of what a layer needs.

`split` holds out every n-th sequence of each domain, so that plans can be
evaluated on prompts they were not built from. `merge` joins traces of one
model recorded the same way, for example one hotset-generate run per prompt,
into one trace with a sequence per input. `export-jsonl` writes a trace
as plain JSONL for other tools, and `import --from jsonl` reads it back.

## How many prompts?

The plan can only keep what the trace shows. In the
[benchmarks](../benchmarks.md), 36 prompts with 128 tokens each were enough
for a plan that reached 50 to 60 % hits on a prompt outside the trace.
Prompts from the domains you will actually run matter more than their
number.
