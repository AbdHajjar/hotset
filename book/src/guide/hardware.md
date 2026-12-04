# Hardware profiles and simulation

## Probe

```sh
hotset probe --dir /mnt/nvme --out hw.toml
```

`probe` measures RAM read bandwidth and, through a temporary file of
`--file-size` bytes in `--dir`, the SSD's direct-read throughput at several
request sizes and queue depths and its 4 KiB read latency. It measures each
I/O backend the operating system offers: a thread pool everywhere, io_uring
on Linux, overlapped reads on Windows. It refuses directories that live in
RAM, since those would measure memory, not the disk. Probe the drive that
will hold the expert pack.

The profile is TOML:

```toml
[[tier]]
name = "ram"
capacity_bytes = 68622708736
read_gbps = 28.09
source = "measured"

[[tier]]
name = "ssd"
capacity_bytes = 999027634176
latency_us = 72.3
source = "measured"

[[tier.curve]]
block = 262144
qd = 1
gbps = 1.44
```

Tiers measured elsewhere, such as a GPU, and links between tiers can be
added by hand with `source = "datasheet"` or `source = "user"`.

## Simulate cache policies

```sh
hotset simulate holdout.hst --model model.gguf --budget 4G \
    --profile train.hst --scope global --semantics bypass
hotset simulate holdout.hst --model model.gguf --budget 4G --hw hw.toml
```

`simulate` replays a trace's decode micro-batches against a fast tier of
`--budget` bytes under static pins (the most requested experts of
`--profile`), LRU, LFU, decayed LFU and Belady's MIN, and shows each as a
share of MIN's hits. MIN is the offline optimum for a cache that admits what
it misses; static pins start resident and never admit, so under `fetch` they
can beat it.

| option | meaning |
|---|---|
| `--scope layer` | every layer gets an equal share of the budget |
| `--scope global` | layers compete for the budget |
| `--semantics fetch` | every miss is copied into the fast tier |
| `--semantics bypass` | a miss is computed where it lives |
| `--half-life H` | decayed LFU's half-life in decode micro-batches |
| `--admit R` | under bypass, admit a miss only if its decayed count is at least R times that of the expert it would evict |
| `--prefetch P` | time each layer's misses as read ahead while the layer before computes, with a share P of them predicted right |

With `--hw`, `simulate` predicts decode tokens per second for each policy
from bytes over bandwidth. Every micro-batch reads the dense weights and its
hits from the fast tier. Under `fetch`, misses are first copied in from the
slow tier; under `bypass`, they are computed in the slow tier while
admissions are copied alongside, which needs `read_gbps` on the slow tier.
`--fast` and `--slow` name the tiers; by default they are the profile's
first two.

Each policy is also shown as a share of a speed-of-light bound, the time no
placement can beat given the bytes each tier and link must move. The bound
lets both tiers and the link work at once and ignores latency, so real
policies stay below 100 %.

## Calibrate

Without calibration, a tier computes on its weights at its read bandwidth,
so predictions are upper estimates where compute dominates. Measure the
engine's own speed once, with every expert in memory (a plan with a budget
of every expert, or stock llama.cpp when the model fits), and set the
tier's compute rate from it:

```sh
hotset calibrate-compute hw.toml --model model.gguf --measured 6.59
```

This writes `compute_gbps` to the first tier (`--tier` names another): the
weight bytes one decode token computes through, times the measured tokens
per second, and drops the runs recorded with `--predicted` before, which
measured predictions made without the rate. The rate depends on the
engine, its thread count and the model's quantization, so calibrate with
the model you plan for.

To see how far predictions still are from real runs, record them:

```sh
hotset calibrate hw.toml --predicted 5.25 --measured 5.59 \
    --note "hotset-generate, llama.cpp d8123504, -t 16 -n 128"
```

`calibrate` appends the run to the profile. From then on, every prediction
comes with the range of measured-over-predicted ratios. Runs are kept per
profile, not per model or setting, so record runs of the setup you predict.
