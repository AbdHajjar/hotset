# Prior art

hotset builds on the ideas and measurements of these projects and papers.

Engines that stream or tier experts:

- [llama.cpp](https://github.com/ggml-org/llama.cpp): tensor overrides
  (`-ot`), `--cpu-moe`, `--n-cpu-moe`; placement per tensor, i.e. per layer's
  expert bank. See also the
  [MoE offload guide](https://huggingface.co/blog/Doctor-Shotgun/llamacpp-moe-offload-guide)
  and the [disk-backed MoE discussion](https://github.com/ggml-org/llama.cpp/discussions/23324).
- [Strata](https://github.com/Niko1221/Strata): hot experts in VRAM, the rest in
  RAM or on disk, ranked by a profile of the user's prompts.
- [SGLang SSD Expert Pack](https://lmsys.org/blog/2026-08-29-sglang-ssd-expert-pack/):
  routed experts on NVMe with direct I/O and a bounded GPU cache.
- Transformers expert streaming
  ([blog](https://huggingface.co/blog/moe-expert-streaming),
  [PR #50717](https://github.com/huggingface/transformers/pull/50717)): shared
  slot pool, one contiguous read per expert, next-layer routers for prefetch.
- [BigMoeOnEdge](https://github.com/Helldez/BigMoeOnEdge): streams experts inside
  stock llama.cpp through the `cb_eval` callback.
- llama.cpp's own `lazy_mode`: tensors an architecture marks (per-layer token
  embeddings at d8123504) stay on disk and their rows are read on demand.

Trace analysis and cache simulation:

- [moe-speed-of-light](https://github.com/harshithkantamneni/moe-speed-of-light):
  exact routing traces, Belady MIN, a bytes-over-bandwidth decode model and a
  speed-of-light bound.
- [moe-cache-lab](https://github.com/dutch1710/moe-cache-lab): canonical routing
  trace format and byte-capacity cache replay.
- [Megatron-Core](https://github.com/NVIDIA/Megatron-LM) router tracing
  (`--moe-routing-trace-path`): per-step expert selections from training and
  inference runs.
- [MoE-Infinity cache simulator](https://github.com/EfficientMoE/MoE-Infinity/pull/288):
  Belady-optimal simulation and a policy library.
- [moe-trace-analysis](https://github.com/bonginn/moe-trace-analysis): router
  logits and cross-layer predictions from Hugging Face models.

Papers:

- Eliseev and Mazur, [Fast inference of MoE models with offloading](https://arxiv.org/abs/2312.17238)
- [HOBBIT](https://arxiv.org/abs/2411.01433),
  [AdapMoE](https://arxiv.org/abs/2408.10284),
  [ProMoE](https://arxiv.org/abs/2410.22134),
  [PreScope](https://arxiv.org/abs/2509.23638),
  [pre-attention expert prediction](https://arxiv.org/abs/2511.10676)
- [Reproducible evaluation of MoE expert caching](https://arxiv.org/abs/2608.07911),
  [routing locality](https://arxiv.org/abs/2608.18261),
  [routing capture and graph reuse](https://arxiv.org/abs/2610.20826),
  [WiSP](https://arxiv.org/abs/2606.21868)

