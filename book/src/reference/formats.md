# File formats

All binary formats are little-endian. Every file that refers to a model
carries the model's fingerprint, and the commands refuse files made for
another model.

## Routing traces (`.hst`)

```text
header   magic "HSTRACE\0" (8 bytes), version u16 = 1,
         metadata length u32, metadata as UTF-8 JSON
chunk*   token count u32 (1 to 65536), compressed length u64,
         one zstd frame holding the chunk's columns back to back:
         seq u32[n], pos u32[n], phase u8[n] (0 prefill, 1 decode),
         ubatch u32[n], then for each layer in metadata order the
         expert ids u16[n * top_k], token-major; at most 64 MiB
         decompressed
footer   chunk count u32, then per chunk its offset u64, first token
         u64 and token count u32; then the footer offset u64 and the
         magic again
```

The metadata holds the model fingerprint and architecture, the traced MoE
layers with their block index, expert count and `top_k`, how the tokens
were produced (generated greedily or sampled, teacher-forced, or recorded
from a runtime), the source
tool, engine and sampler, the prompt set's hash and the sequences with
their domains. Readers check every structural field and
validate every chunk, so a file that reads is a valid trace. The
[`hotset-trace`](https://docs.rs/hotset-trace) crate reads and writes the
format.

`hotset export-jsonl` writes the same content as JSONL, and
`hotset import --from jsonl` reads it back. The first line holds the
metadata, every later line one token:

```text
{"hotset_trace":1,"meta":{"layers":[{"block":0,"experts":8,"top_k":2}],...}}
{"seq":0,"pos":0,"phase":"prefill","ubatch":0,"experts":[[3,5]]}
```

`experts` holds one array of `top_k` ids per traced layer, in layer order.
Unknown fields are rejected.

## Hardware profiles (`hw.toml`)

```toml
[[tier]]
name = "ram"                 # name that plans and commands refer to
capacity_bytes = 68622708736
read_gbps = 28.09            # read bandwidth of the device computing on this tier
compute_gbps = 17.11         # optional: weight bytes per second decode computes through
source = "measured"          # measured, datasheet or user

[[tier]]
name = "ssd"
capacity_bytes = 999027634176
latency_us = 72.3            # latency of one small read
source = "measured"

[[tier.curve]]               # read throughput of the tier above
block = 262144               # bytes per request
qd = 16                      # requests in flight
gbps = 5.1
backend = "overlapped"       # threads (default), io_uring or overlapped

[[link]]                     # optional: a copy path between two tiers
from = "ram"
to = "vram"
gbps = 12.0
source = "datasheet"

[system]
unified_memory = false       # CPU and GPU share one memory
cpu_isa = ["avx2"]
cores = 32

[[calibration]]              # appended by `hotset calibrate`
predicted_tps = 6.47
measured_tps = 4.40
note = "hotset-generate, llama.cpp d8123504, -t 16 -n 128"
```

Tiers are listed fastest first. Unknown keys are rejected. The values above
are examples; `hotset probe` writes the measured ones.

## Plans (`.json`)

```json
{
  "format": 1,
  "generation": 1,
  "parent": "gen0.json",
  "planner": "evolved",
  "model": "c4fc7994…",
  "hardware": "44c606c4a35c53cf",
  "fast": "ram",
  "slow": "ssd",
  "budget": 2684354560,
  "semantics": "fetch",
  "traces": { "train": "9191e0c2888a8dc0", "holdout": "e3e143b5e8f0073c" },
  "pinned": [],
  "cache": { "half_life": 16.0, "admit": 0.0, "slots": [8, 8] },
  "fitness": {
    "train":   { "tokens_per_second": 6.55, "hit_rate": 0.674, "of_bound": 0.475, "band": null },
    "holdout": { "tokens_per_second": 6.47, "hit_rate": 0.665, "of_bound": 0.469, "band": null },
    "baseline": { "n_cpu_moe": 42, "train": { … }, "holdout": { … } }
  }
}
```

| key | meaning |
|---|---|
| `generation`, `parent` | 0 and `null` for `hotset plan`; the parent's file name for evolved plans |
| `planner` | `greedy`, `layers` or `evolved` |
| `model`, `hardware` | fingerprints of the model and the hardware profile |
| `fast`, `slow`, `budget` | the tiers and the fast-tier byte budget for routed experts |
| `semantics` | `fetch` (hotset runtime) or `bypass` (llama.cpp) |
| `traces` | hashes of the training and held-out traces |
| `pinned` | `[block, expert]` pairs that stay in the fast tier |
| `cache` | evolved plans only: decayed-LFU half-life, admission ratio and slots per MoE layer |
| `fitness` | predicted speed, hit rate and share of the bound on each trace, for the plan and for the block baseline; `band` is the calibration range when the profile has runs |

## Expert packs (`.hspack`)

| part | contents |
|---|---|
| header, 64 bytes | magic `HSPACK\0\0`, `u16` version, `u16` 0, `u32` alignment, model fingerprint, `u64` index length, `u64` data offset |
| index | size classes, then per MoE layer its block, size class, part ranges and one entry (offset, BLAKE3) per expert |
| data | one block per expert (gate, up and down back to back), zero-padded to the alignment (4096 bytes) |
| footer, 40 bytes | BLAKE3 of header and index, magic `HSPKEND\0` |

Offsets are absolute. The [`hotset-pack`](https://docs.rs/hotset-pack) crate
writes and verifies packs.
