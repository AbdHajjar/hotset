# Benchmarks

Every number on this page was measured on one machine, with the model,
command line and versions next to it. Other machines, drives and models
will give other numbers. Decode speed is from `hotset-generate`'s JSON
report; peak working set is the process's, as the operating system reports
it.

## Setup

| | |
|---|---|
| CPU | AMD Ryzen 9 5950X (16 cores, 32 threads, AVX2) |
| RAM | 64 GB |
| GPU | NVIDIA GTX 1650 4 GiB, PCIe 3.0 x16 (GPU runs only) |
| Disk | SanDisk Extreme 1TB NVMe |
| OS | Windows 11 (native runs); Docker Desktop's WSL2 VM, Linux 6.18.58.1, cgroup v2, 25 GB, 32 CPUs (memory-limit runs) |
| llama.cpp | `d8123504`, built the same way for stock and hotset runs |
| Models | `gpt-oss-20b-MXFP4.gguf` from ggml-org/gpt-oss-20b-GGUF (commit 41e8a94d), 12.1 GB; Qwen3-30B-A3B Q4_K_M, 18.6 GB (48 blocks of 128 experts, top-8) |

Plans were made from traces captured with `hotset capture` and split with
`hotset split --every 5`. The benchmark prompt is not part of any trace.

## Under a memory limit

The runs ran in Docker containers started with `--memory=M --memory-swap=M`,
which counts the page cache against the limit. Model and pack lived on the
VM's ext4 disk (about 5 GB/s with io_uring per `hotset probe`). Each run
dropped the page cache, then ran

```sh
hotset-generate -m MODEL -t 16 -n 128 \
    -p "A train leaves at 9:40 and travels 312 km at 78 km/h. When does it arrive? Explain step by step." \
    [--pack PACK --plan PLAN --hw hw.toml]
```

Plans were made for each limit with
`plan --planner greedy --fast ram --slow ssd --semantics fetch` on the
probed profile. Every run produced the tokens of the unlimited stock run.

### gpt-oss-20b

hotset 2a070d2 (stock runs 384270d); plans evolved further with
`evolve --generations 40 --seed 0`. Stock ran once per limit, hotset three
times; the table gives the range.

| memory limit | stock llama.cpp, tok/s | hotset, tok/s | plan budget |
|---|---|---|---|
| none | 8.49 | 3.33 to 3.57 | 1600M |
| 8 GB | 1.08 | 5.26 to 5.60 | 4096M |
| 6 GB | 0.32 | 4.12 to 4.35 | 2560M |
| 5 GB | 0.32 | 2.80 to 3.60 | 1600M |

Under a limit, stock llama.cpp pages expert weights back in from the model
file on every token. A budget too large for the limit (4096M under 6 GB,
2560M under 5 GB) evicts the dense weights instead; both ran at 0.42 tok/s
(370ddd6). `hotset-generate` now warns about such a plan at load.

### Qwen3-30B-A3B

hotset 49088dc, greedy plans without `evolve` (the unlimited run used the
4096M plan).

| memory limit | stock llama.cpp, tok/s | hotset, tok/s | hotset `--prefetch`, tok/s | plan budget |
|---|---|---|---|---|
| none | 6.11 | 4.19 | | 4096M |
| 8 GB | 0.158 | 4.26, 4.28 | 4.37 | 4096M |
| 6 GB | 0.089 | 3.76, 3.80 | 3.79 | 2560M |
| 5 GB | 0.089 | 3.40, 3.48 | 3.39 | 1600M |

### What the profile adds

The same budgets spent three ways, on Qwen3-30B-A3B in the runs above: on
whole blocks at the end of the model (the `pin blocks N+` baseline that
`plan` prints), on the experts the trace selects most (`greedy`), and on
the evolved per-layer cache. Hit rates are measured over the 52062 expert
requests of each run.

| memory limit | plan | tok/s | hit rate |
|---|---|---|---|
| 6 GB | blocks 42+ pinned, 2560M | 3.18, 3.20 | 12.4 % |
| 6 GB | greedy, 2560M | 3.76, 3.80 | 38.9 % |
| 6 GB | evolved, 2560M | 3.84 to 4.47 (4 runs) | 60.2 % |
| 5 GB | blocks 44+ pinned, 1600M | 3.08, 3.08 | 8.2 % |
| 5 GB | greedy, 1600M | 3.40, 3.48 | 27.8 % |
| 5 GB | evolved, 1600M | 3.96, 3.96 | 49.9 % |

All runs produced the same tokens. The planner predicted 66.5 % and 54.4 %
hits for the evolved plans on the held-out trace.

## Without a memory limit

When the whole model fits in the page cache, stock llama.cpp is faster:
every hotset miss is a read from disk, while stock reads from RAM. What
hotset buys there is memory.

Native Windows, pack on the SanDisk drive, 16 threads.

| model | run | tok/s | peak working set |
|---|---|---|---|
| gpt-oss-20b, 512 tokens | stock llama.cpp | 8.63 | 11.53 GB |
| gpt-oss-20b, 512 tokens | hotset, evolved 1600M plan | 3.57 | 4.71 GB |
| Qwen3-30B-A3B, 64 tokens | stock llama.cpp | 8.31 | 12.27 GB |
| Qwen3-30B-A3B, 64 tokens | hotset, greedy 4G plan | 4.84 | 6.69 GB |
| Qwen3-30B-A3B, 64 tokens | hotset, greedy 4G plan, `--prefetch` | 5.27 | 6.69 GB |

gpt-oss: hotset 0.1.0, prompt "Write a detailed tutorial on implementing a
B-tree in C, with code.", tokens identical to stock; 77.7 s of the 143.2 s
decode were synchronous reads. Qwen: hotset 49088dc, prompt "Explain how a
hash map works.", one run each, identical tokens.

## Read-ahead

`--prefetch` reads the experts the next block's router predicts while the
current block computes. It covered 64 % of the misses on gpt-oss and cut
synchronous read time by about 60 %, but decode gained little:

| run | without | with `--prefetch` |
|---|---|---|
| gpt-oss-20b, 2560M plan, 6 GB limit (1f09af4) | 4.11, 4.14 | 4.28, 4.29 |
| gpt-oss-20b, native, no limit | 4.51, 4.57 | 4.92, 4.64 |
| Qwen3-30B-A3B, native, no limit | 4.84 | 5.27 |

Reading in the background slows compute almost as much as it saves: stock
llama.cpp with the model in RAM dropped from 8.63 to 4.95 tok/s while
another process read the pack. `hotset simulate --prefetch 0.64`, which
does not model that contention, predicted 5.76 to 7.10 tok/s.

## GPU

`hotset-generate --gpu` with a CUDA build, gpt-oss-20b, native Windows,
driver 610.88, CUDA 13.5, hotset 87f3ef7, the prompt and 128 tokens of the
memory-limit runs:

| run | tok/s | peak working set |
|---|---|---|
| hotset `--gpu`, 256M plan | 2.11 | 3.63 GB |
| hotset `--gpu`, 640M plan | 2.36 to 2.42 | 4.01 GB |
| hotset on the CPU, 256M plan | 2.70 | 3.38 GB |
| hotset on the CPU, 640M plan | 3.00 | 3.76 GB |
| stock `--gpu --cpu-moe` | 10.80 | 10.98 GB |

On this GPU the path is slower than hotset on the CPU: every miss also
crosses PCIe (19.7 s of the 52.2 s decode at 640M). Tokens differ from stock
`--gpu --cpu-moe` after 48 tokens because llama.cpp's CUDA and CPU expert
kernels round differently.

## candle example

Qwen3-30B-A3B Q4_K_M, 4G greedy fetch plan (1500 experts), hotset 332c174,
candle 0.11.1, Rust 1.100.0, native Windows,
`hotset-candle --prompt "Explain how a hash map works." -n 64`; both runs
produced the same 64 tokens:

| run | tok/s | peak working set |
|---|---|---|
| hotset slots, 4G plan | 3.23 to 3.34 | 7.76 GiB |
| model file, memory-mapped | 3.98 to 4.64 | 12.96 GiB |

The slot run hit 57.5 % of expert requests. About 1.2 GiB of either working
set is the token embedding, which the example keeps as f32.

## Prediction against measurement

### Static placement in llama.cpp

GTX 1650, llama.cpp b12728 (win-cuda-12.4), gpt-oss-20b. The profile was
calibrated on `llama-bench -p 0 -n 128 -r 5 -t 16 -ngl -1 -ncmoe N` for
N = 24 and 22 only (11.20 and 13.01 tok/s, 0.58 to 0.63 of the uncalibrated
prediction). Plans with three and four expert blocks on the GPU were then
predicted at 12.34 to 13.45 and 12.78 to 13.92 tok/s; their exported `-ot`
arguments, run with the same flags, measured 13.03 and 13.85 tok/s. Two
runs of N = 20 gave 14.09 and 13.55, so runs on this machine drift by
about 4 %.

### Reads

`hotset replay-io` with the evolved gpt-oss plan on the held-out trace
(2089 decode tokens, depth 16, hotset 0.1.0, native Windows, pack on the
SanDisk drive) read 1016 GiB in 250.3 s against a predicted 236.1 s
(1.060×) with the overlapped backend, and in 254.3 s with the thread pool.
The greedy plan read 1.51 TiB in 374.2 s against 347.7 s (1.076×).

### Decode

Predictions count bytes over bandwidth and ignore compute, so on these
machines they overestimate decode speed: the evolved Qwen plan was
predicted at 6.47 tok/s on the held-out trace and measured at 3.84 to 4.47
under 6 GB. Record measured runs with `hotset calibrate` to get the ratio
next to every prediction.
