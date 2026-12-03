# How it works

## The problem

In a MoE layer, a router picks `top_k` of the layer's experts for each
token. Qwen3-30B-A3B, for example, has 48 MoE blocks of 128 experts and
picks 8 per block, so a token touches 384 of 6144 experts. The experts make
up 17.6 GB of the 18.6 GB model; the dense weights (attention, embeddings,
router) are about 1 GB.

If the experts do not fit in the memory the process may use, each token's
selected experts must be read from storage unless they are already
resident. What decides decode speed is how many of the selected experts are
already in RAM: the *hit rate*. Routing is not uniform. Some experts are
selected far more often than others, and the pattern depends on the
workload, so the best experts to keep resident are the ones *your* prompts
select.

## Routing traces

A routing trace records, for every token and every MoE layer, the experts
the router selected. hotset stores traces in its compressed `.hst` format,
together with the model's fingerprint, so a trace cannot be used with the
wrong model. Traces come from three places:

- `hotset capture` runs prompts through llama.cpp and records the selected
  experts.
- `hotset import` converts traces recorded by other tools.
- The runtime records the routing of real runs (`--trace`), so the next plan
  learns from production use.

`hotset split` holds out part of a trace. Plans are built on the training
part and judged on the held-out part, so a plan's predicted speed is
measured on prompts it has not seen.

## Tiers and the hardware profile

hotset describes memory as tiers: `ram`, `ssd`, and optionally a GPU's
VRAM. `hotset probe` measures RAM bandwidth and the SSD's read throughput at
several request sizes and queue depths, for each I/O backend the operating
system offers (a thread pool everywhere, io_uring on Linux, overlapped I/O on
Windows). The result is a TOML hardware profile that every prediction uses.

## Simulation

`hotset simulate` replays a trace's decode steps against a fast tier of a
given size, under several cache policies (static pins, LRU, LFU, decayed
LFU) and Belady's MIN, the offline optimum. With a hardware profile it also
predicts decode tokens per second from the bytes each step moves, and
compares each policy with a speed-of-light bound: the time no placement can
beat given the bytes each tier must move.

Two miss semantics are modelled:

- **fetch:** every miss is copied into the fast tier before it is used. This
  is what the hotset runtime does.
- **bypass:** a miss is computed where it lives. This is what llama.cpp does
  for experts kept on the CPU while the rest runs on a GPU.

## Plans

A plan is a JSON file that says which experts live in the fast tier for a
byte budget. `hotset plan` makes a static plan: it pins the experts that the
training trace selects most often (`--planner greedy`) or whole blocks
(`--planner layers`, the only granularity llama.cpp's `-ot` can express).
Each plan records the model and hardware fingerprints, the hashes of the
traces it was built and judged on, and its predicted hit rate and speed on
both.

`hotset evolve` turns a plan into a cache. Each MoE layer gets its own number
of slots, and a decayed-LFU cache decides which experts stay in them while
decoding. An evolution strategy searches the per-layer split of the budget,
the cache's half-life and its admission threshold, scored on the training
trace. The child replaces its parent only if it is faster on the held-out
trace, and every plan names its parent, so `hotset lineage` can list a
directory of plans by generation.

## Expert packs

GGUF files store all experts of a layer as one stacked tensor per
projection, so one expert's gate, up and down weights lie in three distant
places. An expert pack is a sidecar file that stores every expert as one
aligned, contiguous block, so the runtime reads an expert with a single
direct read. The GGUF file stays untouched and still serves the dense
weights. `hotset verify-pack` compares every byte of the pack with the
model.

## The runtime

The runtime holds the plan's slots in RAM. When the engine has routed a
layer, it hands the selected expert ids to the runtime, which returns a slot
for each: a hit if the expert is resident, otherwise after reading it from
the pack into a slot or a staging area. The engine then computes on the
slots instead of the model's expert tensor. Router weights stay untouched,
so the model computes exactly what it would compute without hotset.

With read-ahead enabled, after routing a block the llama.cpp integration
runs the next block's router on the current hidden state and asks the
runtime to read the experts it predicts while the current block computes.
Routing still comes from the model; a wrong prediction only costs a read.

The runtime is exposed through a C API, and `integrations/llama.cpp` uses it
from llama.cpp's eval callback, without patching llama.cpp.
