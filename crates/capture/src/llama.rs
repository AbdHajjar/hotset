//! Runs prompts through llama.cpp and records the top-k routing nodes.
//!
//! All `unsafe` in this crate is here: calls into the C API of the llama.cpp
//! revision bundled by `llama-cpp-sys-2`, and the evaluation callback.

use std::ffi::{CStr, CString, c_char, c_void};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::ptr::{self, NonNull};
use std::time::{SystemTime, UNIX_EPOCH};

use hotset_model::ModelLayout;
use hotset_trace::{Meta, Phase, Provenance, Sequence, Tokens, Trace};
use llama_cpp_sys_2 as sys;

use crate::{Batch, Collector, Error, Prompt, PromptSet, topk_node};

/// Engine recorded in captured traces; must match the pinned dependency.
pub const ENGINE: &str = "llama.cpp d8123504 (llama-cpp-sys-2 0.1.161)";

/// Tokens per micro-batch, llama.cpp's default `n_ubatch`.
const UBATCH: u32 = 512;

/// How the answer tokens are produced.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Mode {
    /// The model's most likely token.
    Greedy,
    /// Sampled at a temperature with a seeded generator.
    Sampled {
        /// Softmax temperature.
        temp: f32,
        /// Generator seed.
        seed: u32,
    },
    /// The prompt set's reference answers.
    TeacherForced,
}

/// What to capture.
#[derive(Debug, Clone)]
pub struct Options {
    /// GGUF model; for split models, the first file.
    pub model: PathBuf,
    /// Prompt set to run.
    pub prompts: PromptSet,
    /// Name of the prompt set, recorded as the trace source.
    pub source: String,
    /// How answers are produced.
    pub mode: Mode,
    /// Decode tokens per prompt, generated or forced.
    pub max_tokens: usize,
    /// Context length in tokens.
    pub ctx: u32,
    /// CPU threads.
    pub threads: u32,
}

/// Runs every prompt and returns the routing trace; `progress` is called
/// after each prompt with the prompts done and the tokens recorded.
pub fn capture(opts: &Options, mut progress: impl FnMut(usize, usize)) -> Result<Trace, Error> {
    let layout = ModelLayout::open(&opts.model)?;
    let node = topk_node(&layout)?;
    let forced = opts.mode == Mode::TeacherForced;
    if let Some(i) = (opts.prompts.prompts.iter()).position(|p| forced && p.answer.is_none()) {
        return Err(Error::Input(format!(
            "prompt {} has no `answer`; teacher forcing needs one on every prompt",
            i + 1
        )));
    }
    if u32::try_from(opts.prompts.prompts.len()).is_err() || i32::try_from(opts.ctx).is_err() {
        return Err(Error::Input(
            "more than 2^32 prompts or a context beyond 2^31 tokens".into(),
        ));
    }
    let (provenance, sampler) = match opts.mode {
        Mode::Greedy => (Provenance::SelfGreedy, Some("greedy".to_owned())),
        Mode::Sampled { temp, seed } => (
            Provenance::SelfSampled,
            Some(format!("temp {temp}, seed {seed}")),
        ),
        Mode::TeacherForced => (Provenance::TeacherForced, None),
    };
    let mut meta = Meta::for_model(&layout, provenance, opts.source.clone());
    meta.engine = Some(ENGINE.to_owned());
    meta.sampler = sampler;
    meta.prompt_set_hash = Some(opts.prompts.hash.clone());
    meta.created_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .map(|d| d.as_secs());
    meta.sequences = opts
        .prompts
        .prompts
        .iter()
        .map(|p| Sequence {
            domain: p.domain.clone(),
        })
        .collect();

    let mut engine = Engine::new(
        &opts.model,
        opts.ctx,
        opts.threads,
        Watch::Routing(Collector::new(&meta.layers, node)),
    )?;
    let (model, ctx) = (&engine.model, &engine.ctx);
    let template = model.chat_template();
    // Encode every prompt first so one that does not fit fails before hours of decoding.
    let encoded = (opts.prompts.prompts.iter().enumerate())
        .map(|(i, prompt)| {
            let (input, answer) = model.encode(template, prompt, forced)?;
            if input.len() >= ctx.n_ctx {
                return Err(Error::Input(format!(
                    "prompt {} has {} tokens, the context holds {}; raise --ctx",
                    i + 1,
                    input.len(),
                    ctx.n_ctx
                )));
            }
            Ok((input, answer))
        })
        .collect::<Result<Vec<_>, Error>>()?;
    let sampler = Sampler::new(opts.mode)?;
    let mut run = Run {
        ctx,
        hook: &mut engine.hook,
        batch: BatchBuf::new(UBATCH as usize)?,
        tokens: Tokens::new(meta.layers.len()),
        ubatch: 0,
    };
    for (i, (input, answer)) in encoded.iter().enumerate() {
        let seq = u32::try_from(i).expect("the prompt count was checked to fit u32");
        // SAFETY: `ctx` is a live context; clearing its memory has no other precondition.
        unsafe { sys::llama_memory_clear(sys::llama_get_memory(ctx.raw.as_ptr()), true) };
        for (i, chunk) in input.chunks(UBATCH as usize).enumerate() {
            run.step(seq, i * UBATCH as usize, chunk, Phase::Prefill)?;
        }
        let mut pos = input.len();
        while pos - input.len() < opts.max_tokens && pos < ctx.n_ctx {
            let token = match answer {
                Some(answer) => match answer.get(pos - input.len()) {
                    Some(&t) => t,
                    None => break,
                },
                None => {
                    let t = sampler.sample(ctx);
                    if model.is_end(t) {
                        break;
                    }
                    t
                }
            };
            run.step(seq, pos, &[token], Phase::Decode)?;
            pos += 1;
        }
        progress(i + 1, run.tokens.len());
    }
    let trace = Trace {
        meta,
        tokens: run.tokens,
    };
    trace.validate()?;
    Ok(trace)
}

/// Names of the graph nodes llama.cpp evaluates for one token, in order of
/// first appearance; used to find an architecture's routing node.
pub fn node_names(model_path: &Path) -> Result<Vec<String>, Error> {
    let mut engine = Engine::new(model_path, 256, 1, Watch::Names(Vec::new()))?;
    let mut batch = BatchBuf::new(1)?;
    // SAFETY: the model is live; the vocabulary lives as long as the model.
    let bos = unsafe { sys::llama_vocab_bos(engine.model.vocab) };
    batch.decode(&engine.ctx, 0, &[bos.max(0)])?;
    let Watch::Names(names) = &mut engine.hook.state().watch else {
        unreachable!("the hook was created to collect names");
    };
    Ok(std::mem::take(names))
}

/// A loaded model with one context. Fields drop in declaration order: the
/// context before the model it runs and the hook it calls.
struct Engine {
    ctx: Context,
    model: Model,
    hook: Hook,
}

impl Engine {
    fn new(path: &Path, n_ctx: u32, threads: u32, watch: Watch) -> Result<Self, Error> {
        let hook = Hook::new(watch);
        let model = Model::load(path)?;
        let ctx = Context::new(&model, n_ctx, threads, &hook)?;
        Ok(Self { ctx, model, hook })
    }
}

/// What the evaluation callback is collecting.
enum Watch {
    Routing(Collector),
    Names(Vec<String>),
}

/// State shared with the evaluation callback. llama.cpp holds a raw pointer
/// to it while the context lives, so Rust touches it only through that same
/// pointer and only between `llama_decode` calls.
struct Hook {
    state: NonNull<HookState>,
}

struct HookState {
    watch: Watch,
    error: Option<Error>,
    buf: Vec<u8>,
}

impl Hook {
    fn new(watch: Watch) -> Self {
        let state = Box::new(HookState {
            watch,
            error: None,
            buf: Vec::new(),
        });
        Self {
            state: NonNull::from(Box::leak(state)),
        }
    }

    /// Exclusive access between `llama_decode` calls.
    fn state(&mut self) -> &mut HookState {
        // SAFETY: the pointer comes from a leaked box freed only in `drop`,
        // and llama.cpp dereferences it only inside `llama_decode`, which
        // never runs while this borrow lives (single-threaded driver).
        unsafe { &mut *self.state.as_ptr() }
    }
}

impl Drop for Hook {
    fn drop(&mut self) {
        // SAFETY: created by `Box::leak` in `new`; the context that held the
        // pointer is dropped before the hook (see `Engine`).
        drop(unsafe { Box::from_raw(self.state.as_ptr()) });
    }
}

/// The scheduler's evaluation callback: with `ask`, whether the node's
/// output is needed; otherwise reads it. Returning false after a read stops
/// only the current graph split; the stored error is what the driver reports.
unsafe extern "C" fn observe(t: *mut sys::ggml_tensor, ask: bool, user: *mut c_void) -> bool {
    // SAFETY: `user` is the `HookState` pointer registered with the context,
    // valid while the context lives; `t` is a live graph node.
    let (state, t) = unsafe { (&mut *user.cast::<HookState>(), &*t) };
    // SAFETY: ggml node names are NUL-terminated within their fixed array.
    let name = unsafe { CStr::from_ptr(t.name.as_ptr()) }.to_string_lossy();
    match &mut state.watch {
        Watch::Names(names) => {
            if ask && !names.iter().any(|n| *n == name) {
                names.push(name.into_owned());
            }
            false
        }
        Watch::Routing(collector) if ask => collector.wants(&name),
        Watch::Routing(collector) => {
            if state.error.is_some() {
                return false;
            }
            let result = read_topk(t, &mut state.buf)
                .and_then(|(k, rows, stride)| collector.record(&name, k, rows, stride, &state.buf));
            if let Err(e) = result {
                state.error = Some(e);
                return false;
            }
            true
        }
    }
}

/// Copies a top-k node into `buf`; returns ids per row, rows and row stride.
fn read_topk(t: &sys::ggml_tensor, buf: &mut Vec<u8>) -> Result<(usize, usize, usize), Error> {
    let name = || {
        // SAFETY: as in `observe`.
        unsafe { CStr::from_ptr(t.name.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    };
    if t.type_ != sys::GGML_TYPE_I32 || t.nb[0] != 4 || t.ne[2] != 1 || t.ne[3] != 1 {
        return Err(Error::Events(format!(
            "{} is not a matrix of i32 expert ids (type {}, shape {:?})",
            name(),
            t.type_,
            t.ne
        )));
    }
    let (Ok(k), Ok(rows)) = (usize::try_from(t.ne[0]), usize::try_from(t.ne[1])) else {
        return Err(Error::Events(format!("{} has a negative shape", name())));
    };
    // SAFETY: `t` is a live node; nbytes covers the strided span of a view.
    let len = unsafe { sys::ggml_nbytes(t) };
    buf.resize(len, 0);
    // SAFETY: `buf` holds `len` bytes, which is the tensor's full span.
    unsafe { sys::ggml_backend_tensor_get(t, buf.as_mut_ptr().cast(), 0, len) };
    Ok((k, rows, t.nb[1]))
}

struct Model {
    raw: NonNull<sys::llama_model>,
    vocab: *const sys::llama_vocab,
}

impl Model {
    fn load(path: &Path) -> Result<Self, Error> {
        init_backend();
        let c_path = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| Error::Llama(format!("{} contains a NUL character", path.display())))?;
        // SAFETY: default parameters with a valid NUL-terminated path.
        let raw = unsafe {
            let mut params = sys::llama_model_default_params();
            params.n_gpu_layers = 0;
            // Repacked weights are an anonymous copy of the model (21 GB for
            // Mixtral Q4_K_M); hotset-generate does not repack either.
            params.use_extra_bufts = false;
            sys::llama_model_load_from_file(c_path.as_ptr(), params)
        };
        let raw = NonNull::new(raw)
            .ok_or_else(|| Error::Llama(format!("cannot load {}", path.display())))?;
        // SAFETY: `raw` is a loaded model.
        let vocab = unsafe { sys::llama_model_get_vocab(raw.as_ptr()) };
        Ok(Self { raw, vocab })
    }

    /// The model's default chat template, if it has one.
    fn chat_template(&self) -> Option<&CStr> {
        // SAFETY: the returned string lives as long as the model.
        let tmpl = unsafe { sys::llama_model_chat_template(self.raw.as_ptr(), ptr::null()) };
        // SAFETY: non-null results are NUL-terminated.
        (!tmpl.is_null()).then(|| unsafe { CStr::from_ptr(tmpl) })
    }

    fn is_end(&self, token: sys::llama_token) -> bool {
        // SAFETY: the vocabulary lives as long as the model.
        unsafe { sys::llama_vocab_is_eog(self.vocab, token) }
    }

    /// Prompt tokens and, when teacher forcing, the answer tokens after them.
    fn encode(
        &self,
        template: Option<&CStr>,
        prompt: &Prompt,
        forced: bool,
    ) -> Result<(Vec<sys::llama_token>, Option<Vec<sys::llama_token>>), Error> {
        let user = [("user", prompt.prompt.as_str())];
        let input = self.tokenize(&apply_template(template, &user, true)?)?;
        if !forced {
            return Ok((input, None));
        }
        let answer = (prompt.answer.as_deref()).expect("answers are checked before loading");
        let full = apply_template(template, &[user[0], ("assistant", answer)], false)?;
        let full = self.tokenize(&full)?;
        if !full.starts_with(&input) {
            return Err(Error::Llama(
                "the templated answer does not extend the templated prompt token by token".into(),
            ));
        }
        let answer = full[input.len()..].to_vec();
        Ok((input, Some(answer)))
    }

    fn tokenize(&self, text: &str) -> Result<Vec<sys::llama_token>, Error> {
        let len = i32::try_from(text.len()).map_err(|_| Error::Llama("prompt too long".into()))?;
        let mut tokens = vec![0; text.len() + 2];
        for _ in 0..2 {
            let cap = i32::try_from(tokens.len()).unwrap_or(i32::MAX);
            // SAFETY: `text` is valid for `len` bytes and `tokens` for `cap` entries.
            let n = unsafe {
                sys::llama_tokenize(
                    self.vocab,
                    text.as_ptr().cast(),
                    len,
                    tokens.as_mut_ptr(),
                    cap,
                    true,
                    true,
                )
            };
            match usize::try_from(n) {
                Ok(n) => {
                    tokens.truncate(n);
                    return Ok(tokens);
                }
                Err(_) => tokens.resize(n.unsigned_abs() as usize, 0),
            }
        }
        Err(Error::Llama(
            "tokenization did not fit its reported size".into(),
        ))
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        // SAFETY: loaded in `load`, freed once; contexts are dropped first.
        unsafe { sys::llama_model_free(self.raw.as_ptr()) };
    }
}

/// Formats `messages` with the model's template, or joins their contents
/// when the model has none.
fn apply_template(
    template: Option<&CStr>,
    messages: &[(&str, &str)],
    add_assistant: bool,
) -> Result<String, Error> {
    let Some(template) = template else {
        return Ok(messages.iter().map(|m| m.1).collect());
    };
    let owned: Vec<(CString, CString)> = messages
        .iter()
        .map(|(role, content)| {
            let c = |s: &str| {
                CString::new(s).map_err(|_| Error::Llama("text contains a NUL character".into()))
            };
            Ok((c(role)?, c(content)?))
        })
        .collect::<Result<_, Error>>()?;
    let chat: Vec<sys::llama_chat_message> = owned
        .iter()
        .map(|(role, content)| sys::llama_chat_message {
            role: role.as_ptr(),
            content: content.as_ptr(),
        })
        .collect();
    let mut buf = vec![0u8; 2 * messages.iter().map(|m| m.1.len()).sum::<usize>() + 256];
    for _ in 0..2 {
        let cap = i32::try_from(buf.len()).unwrap_or(i32::MAX);
        // SAFETY: `chat` points to valid messages and `buf` holds `cap` bytes.
        let n = unsafe {
            sys::llama_chat_apply_template(
                template.as_ptr(),
                chat.as_ptr(),
                chat.len(),
                add_assistant,
                buf.as_mut_ptr().cast::<c_char>(),
                cap,
            )
        };
        let n = usize::try_from(n).map_err(|_| {
            Error::Llama("llama.cpp does not support this model's chat template".into())
        })?;
        if n <= buf.len() {
            buf.truncate(n);
            return String::from_utf8(buf)
                .map_err(|_| Error::Llama("the chat template produced invalid UTF-8".into()));
        }
        buf.resize(n, 0);
    }
    Err(Error::Llama(
        "the chat template did not fit its reported size".into(),
    ))
}

struct Context {
    raw: NonNull<sys::llama_context>,
    n_ctx: usize,
}

impl Context {
    fn new(model: &Model, n_ctx: u32, threads: u32, hook: &Hook) -> Result<Self, Error> {
        let threads = i32::try_from(threads.max(1)).unwrap_or(i32::MAX);
        // SAFETY: default parameters; the callback's user data is the hook
        // state, which outlives the context (see `Engine`).
        let raw = unsafe {
            let mut params = sys::llama_context_default_params();
            params.n_ctx = n_ctx;
            params.n_batch = UBATCH;
            params.n_ubatch = UBATCH;
            params.n_seq_max = 1;
            params.n_threads = threads;
            params.n_threads_batch = threads;
            params.no_perf = true;
            params.cb_eval = Some(observe);
            params.cb_eval_user_data = hook.state.as_ptr().cast();
            sys::llama_init_from_model(model.raw.as_ptr(), params)
        };
        let raw =
            NonNull::new(raw).ok_or_else(|| Error::Llama("cannot create a context".into()))?;
        // SAFETY: `raw` is a live context.
        let n_ctx = unsafe { sys::llama_n_ctx(raw.as_ptr()) } as usize;
        Ok(Self { raw, n_ctx })
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: created in `new`, freed once.
        unsafe { sys::llama_free(self.raw.as_ptr()) };
    }
}

struct Sampler(NonNull<sys::llama_sampler>);

impl Sampler {
    fn new(mode: Mode) -> Result<Self, Error> {
        // SAFETY: the chain takes ownership of the samplers added to it.
        let raw = unsafe {
            let chain = sys::llama_sampler_chain_init(sys::llama_sampler_chain_default_params());
            match mode {
                Mode::Sampled { temp, seed } => {
                    sys::llama_sampler_chain_add(chain, sys::llama_sampler_init_temp(temp));
                    sys::llama_sampler_chain_add(chain, sys::llama_sampler_init_dist(seed));
                }
                Mode::Greedy | Mode::TeacherForced => {
                    sys::llama_sampler_chain_add(chain, sys::llama_sampler_init_greedy());
                }
            }
            chain
        };
        NonNull::new(raw)
            .map(Self)
            .ok_or_else(|| Error::Llama("cannot create a sampler".into()))
    }

    /// Samples from the last output of the latest decode.
    fn sample(&self, ctx: &Context) -> sys::llama_token {
        // SAFETY: both are live, and the latest decode produced an output.
        unsafe { sys::llama_sampler_sample(self.0.as_ptr(), ctx.raw.as_ptr(), -1) }
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        // SAFETY: created in `new`, freed once, with its chained samplers.
        unsafe { sys::llama_sampler_free(self.0.as_ptr()) };
    }
}

struct BatchBuf {
    raw: sys::llama_batch,
    cap: usize,
}

impl BatchBuf {
    fn new(cap: usize) -> Result<Self, Error> {
        let n = i32::try_from(cap).map_err(|_| Error::Llama("batch too large".into()))?;
        // SAFETY: allocates token, position, sequence and output arrays for `cap` tokens.
        let raw = unsafe { sys::llama_batch_init(n, 0, 1) };
        Ok(Self { raw, cap })
    }

    /// Decodes `tokens` of sequence 0 from position `pos`, requesting an
    /// output for every token: some architectures drop non-output rows
    /// before the last layer's experts.
    fn decode(
        &mut self,
        ctx: &Context,
        pos: usize,
        tokens: &[sys::llama_token],
    ) -> Result<(), Error> {
        assert!(
            tokens.len() <= self.cap,
            "batch of {} tokens exceeds {}",
            tokens.len(),
            self.cap
        );
        for (i, &token) in tokens.iter().enumerate() {
            let pos = i32::try_from(pos + i).expect("positions stay below the i32 context");
            // SAFETY: `i < cap`, the size the arrays were allocated with; each
            // `seq_id[i]` holds one entry (`n_seq_max` 1).
            unsafe {
                *self.raw.token.add(i) = token;
                *self.raw.pos.add(i) = pos;
                *self.raw.n_seq_id.add(i) = 1;
                **self.raw.seq_id.add(i) = 0;
                *self.raw.logits.add(i) = 1;
            }
        }
        self.raw.n_tokens = i32::try_from(tokens.len()).expect("at most `cap` tokens");
        // SAFETY: the batch is filled for `n_tokens` tokens.
        let rc = unsafe { sys::llama_decode(ctx.raw.as_ptr(), self.raw) };
        if rc == 0 {
            Ok(())
        } else {
            Err(Error::Llama(format!("llama_decode returned {rc}")))
        }
    }
}

impl Drop for BatchBuf {
    fn drop(&mut self) {
        // SAFETY: allocated in `new`, freed once.
        unsafe { sys::llama_batch_free(self.raw) };
    }
}

/// Decodes micro-batches and turns their routing into trace tokens.
struct Run<'a> {
    ctx: &'a Context,
    hook: &'a mut Hook,
    batch: BatchBuf,
    tokens: Tokens,
    ubatch: u32,
}

impl Run<'_> {
    fn step(
        &mut self,
        seq: u32,
        pos: usize,
        tokens: &[sys::llama_token],
        phase: Phase,
    ) -> Result<(), Error> {
        let decoded = self.batch.decode(self.ctx, pos, tokens);
        let state = self.hook.state();
        if let Some(e) = state.error.take() {
            return Err(e);
        }
        decoded?;
        let Watch::Routing(collector) = &mut state.watch else {
            unreachable!("capture hooks collect routing");
        };
        let pos = u32::try_from(pos).expect("positions stay below the u32 context");
        collector.finish(
            Batch {
                seq,
                pos,
                len: tokens.len(),
                phase,
                ubatch: self.ubatch,
            },
            &mut self.tokens,
        )?;
        self.ubatch += 1;
        Ok(())
    }
}

/// Initializes llama.cpp once and keeps only its error messages.
fn init_backend() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        // SAFETY: global initialization with a callback that is valid forever.
        unsafe {
            sys::llama_log_set(Some(log_errors), ptr::null_mut());
            sys::llama_backend_init();
        }
    });
}

unsafe extern "C" fn log_errors(level: sys::ggml_log_level, text: *const c_char, _: *mut c_void) {
    if level == sys::GGML_LOG_LEVEL_ERROR && !text.is_null() {
        // SAFETY: llama.cpp passes NUL-terminated messages.
        let text = unsafe { CStr::from_ptr(text) };
        // A failed write to stderr has nowhere to be reported.
        let _ = std::io::stderr().write_all(text.to_bytes());
    }
}
