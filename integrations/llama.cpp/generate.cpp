// Greedy generation with llama.cpp, experts either where llama.cpp puts them
// (stock) or in hotset's slots (--pack and --plan). Writes the generated
// token ids, one per line, so two runs can be compared token for token.
// --gpu puts every layer on the GPU; hotset then keeps its slots there and
// the expert weights in host memory, as stock does with --cpu-moe.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "hotset_llama.h"
#include "llama.h"

#ifdef _WIN32
#    define WIN32_LEAN_AND_MEAN
#    include <windows.h>
// windows.h first
#    include <psapi.h>
#else
#    include <sys/resource.h>
#endif

namespace {

struct options {
    std::string model, prompt = "Explain how a hash map works.", tokens_out;
    std::string pack, plan, hw, trace_out;
    int         n_predict = 128;
    int         threads   = 0;
    int         n_ctx     = 4096; // keep equal to hotset_runtime::DEFAULT_CONTEXT
    bool        prefetch  = false;
    bool        gpu       = false;
    bool        cpu_moe   = false;
};

[[noreturn]] void usage(const char * argv0) {
    std::fprintf(stderr,
                 "usage: %s -m MODEL [-p PROMPT] [-n N] [-t THREADS] [-c CTX] [-o TOKENS] [--gpu [--cpu-moe]]\n"
                 "          [--pack PACK --plan PLAN [--hw PROFILE] [--trace OUT.hst] [--prefetch]]\n",
                 argv0);
    std::exit(2);
}

options parse(int argc, char ** argv) {
    options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a     = argv[i];
        auto              value = [&]() -> const char * {
            if (i + 1 >= argc) {
                usage(argv[0]);
            }
            return argv[++i];
        };
        if (a == "-m") {
            o.model = value();
        } else if (a == "-p") {
            o.prompt = value();
        } else if (a == "-n") {
            o.n_predict = std::atoi(value());
        } else if (a == "-t") {
            o.threads = std::atoi(value());
        } else if (a == "-c") {
            o.n_ctx = std::atoi(value());
        } else if (a == "-o") {
            o.tokens_out = value();
        } else if (a == "--pack") {
            o.pack = value();
        } else if (a == "--plan") {
            o.plan = value();
        } else if (a == "--hw") {
            o.hw = value();
        } else if (a == "--trace") {
            o.trace_out = value();
        } else if (a == "--prefetch") {
            o.prefetch = true;
        } else if (a == "--gpu") {
            o.gpu = true;
        } else if (a == "--cpu-moe") {
            o.cpu_moe = true;
        } else {
            usage(argv[0]);
        }
    }
    if (o.model.empty() || o.pack.empty() != o.plan.empty() || o.n_predict < 1 || (o.cpu_moe && !o.gpu) ||
        (o.prefetch && o.gpu) || o.n_ctx < 1) {
        usage(argv[0]);
    }
    return o;
}

[[noreturn]] void die(const std::string & message) {
    std::fprintf(stderr, "error: %s\n", message.c_str());
    std::exit(1);
}

// The prompt as one user turn in the model's chat template.
std::string chat(const llama_model * model, const std::string & prompt) {
    const char * tmpl = llama_model_chat_template(model, nullptr);
    if (tmpl == nullptr) {
        return prompt;
    }
    llama_chat_message msg{ "user", prompt.c_str() };
    std::vector<char>  buf(2 * prompt.size() + 1024);
    int                n = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), (int) buf.size());
    if (n > (int) buf.size()) {
        buf.resize(n);
        n = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), (int) buf.size());
    }
    if (n < 0) {
        die("llama.cpp does not support this model's chat template");
    }
    return std::string(buf.data(), n);
}

std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text) {
    const int                n = -llama_tokenize(vocab, text.c_str(), (int) text.size(), nullptr, 0, true, true);
    std::vector<llama_token> out(n);
    if (llama_tokenize(vocab, text.c_str(), (int) text.size(), out.data(), n, true, true) != n) {
        die("tokenizing the prompt failed");
    }
    return out;
}

// Peak resident and current private bytes of this process.
void memory(double & peak_resident, double & private_bytes) {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *) &pmc, sizeof(pmc));
    peak_resident = (double) pmc.PeakWorkingSetSize;
    private_bytes = (double) pmc.PrivateUsage;
#else
    rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
#    ifdef __APPLE__
    peak_resident = (double) ru.ru_maxrss;
#    else
    peak_resident = (double) ru.ru_maxrss * 1024.0;
#    endif
    private_bytes = -1.0;
#endif
}

}  // namespace

int main(int argc, char ** argv) {
    const options o = parse(argc, argv);
    llama_backend_init();
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_WARN) {
            std::fputs(text, stderr);
        }
    }, nullptr);

    ggml_backend_dev_t gpu = nullptr;
    if (o.gpu && (gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) == nullptr) {
        die("this build has no GPU backend");
    }
    auto mparams            = llama_model_default_params();
    mparams.n_gpu_layers    = o.gpu ? 999 : 0;
    // Both modes keep the GGUF layout, so the comparison is like for like.
    mparams.use_extra_bufts = false;
    // hotset serves the experts from the pack, so their weights stay mapped in host memory.
    const llama_model_tensor_buft_override host_experts[] = {
        { "\\.ffn_(up|down|gate|gate_up)_exps\\.weight",
          ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) },
        { nullptr, nullptr },
    };
    if (o.gpu && (o.cpu_moe || !o.pack.empty())) {
        mparams.tensor_buft_overrides = host_experts;
    }
    llama_model * model = llama_model_load_from_file(o.model.c_str(), mparams);
    if (model == nullptr) {
        die("loading " + o.model);
    }

    hotset *       h = nullptr;
    hotset_llama * g = nullptr;
    if (!o.pack.empty()) {
        // Before the slots exist: a plan too large for the machine may not survive their allocation.
        const char * w = nullptr;
        if (hotset_check(o.model.c_str(), o.pack.c_str(), o.plan.c_str(), (size_t) o.n_ctx, 0, &w) != 0) {
            die(hotset_last_error());
        }
        if (w != nullptr) {
            std::fprintf(stderr, "hotset: %s\n", w);
        }
        h = hotset_open(o.model.c_str(), o.pack.c_str(), o.plan.c_str(), o.hw.empty() ? nullptr : o.hw.c_str(), 0, (size_t) o.n_ctx);
        if (h == nullptr) {
            die(hotset_last_error());
        }
        g = hotset_llama_new(h, llama_model_n_layer(model), o.prefetch);
        if (gpu != nullptr && !hotset_llama_offload(g, model, ggml_backend_dev_buffer_type(gpu))) {
            die(hotset_llama_error(g));
        }
    }

    auto cparams              = llama_context_default_params();
    cparams.n_ctx             = o.n_ctx;
    cparams.n_batch           = 512;
    cparams.n_ubatch          = 512;
    cparams.no_perf           = false;
    if (o.threads > 0) {
        cparams.n_threads       = o.threads;
        cparams.n_threads_batch = o.threads;
    }
    if (g != nullptr) {
        cparams.cb_eval           = hotset_llama_eval;
        cparams.cb_eval_user_data = g;
    }
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        die("creating the context");
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::vector<llama_token> prompt = tokenize(vocab, chat(model, o.prompt));
    if ((int) prompt.size() + o.n_predict > o.n_ctx) {
        die("prompt and generation do not fit the context; raise -c");
    }
    auto check = [&](int rc, const char * what) {
        if (g != nullptr && hotset_llama_error(g) != nullptr) {
            die(std::string(what) + ": " + hotset_llama_error(g));
        }
        if (rc != 0) {
            die(std::string(what) + " failed with " + std::to_string(rc));
        }
    };

    using clock         = std::chrono::steady_clock;
    const auto t0       = clock::now();
    llama_batch batch{};
    // llama_decode takes at most n_batch tokens per call
    for (size_t i = 0; i < prompt.size(); i += cparams.n_batch) {
        const int n = (int) std::min<size_t>(cparams.n_batch, prompt.size() - i);
        batch       = llama_batch_get_one(prompt.data() + i, n);
        check(llama_decode(ctx, batch), "prompt");
    }
    const auto t1 = clock::now();

    llama_sampler * smpl = llama_sampler_init_greedy();
    std::vector<llama_token> out;
    llama_token              next = llama_sampler_sample(smpl, ctx, -1);
    out.push_back(next);
    while ((int) out.size() < o.n_predict && !llama_vocab_is_eog(vocab, next)) {
        batch = llama_batch_get_one(&next, 1);
        check(llama_decode(ctx, batch), "decode");
        next = llama_sampler_sample(smpl, ctx, -1);
        out.push_back(next);
    }
    const auto t2 = clock::now();

    const double prefill_s = std::chrono::duration<double>(t1 - t0).count();
    const double decode_s  = std::chrono::duration<double>(t2 - t1).count();
    const int    decoded   = (int) out.size() - 1;  // the first token came from the prompt pass
    double       peak = 0, priv = 0;
    memory(peak, priv);

    if (!o.tokens_out.empty()) {
        FILE * f = std::fopen(o.tokens_out.c_str(), "w");
        if (f == nullptr) {
            die("writing " + o.tokens_out);
        }
        for (llama_token t : out) {
            std::fprintf(f, "%d\n", t);
        }
        std::fclose(f);
    }
    std::printf("{\n  \"mode\": \"%s%s\",\n  \"prompt_tokens\": %zu,\n  \"generated_tokens\": %zu,\n",
                h ? "hotset" : "stock", o.gpu ? (o.cpu_moe ? " gpu cpu-moe" : " gpu") : "", prompt.size(),
                out.size());
    std::printf("  \"prefill_seconds\": %.3f,\n  \"decode_seconds\": %.3f,\n  \"decode_tokens_per_second\": %.3f,\n",
                prefill_s, decode_s, decoded > 0 ? decoded / decode_s : 0.0);
    std::printf("  \"peak_working_set_bytes\": %.0f,\n  \"private_bytes\": %.0f", peak, priv);
    if (h != nullptr) {
        hotset_stats s{};
        hotset_read_stats(h, &s);
        std::printf(
            ",\n  \"requests\": %llu,\n  \"hits\": %llu,\n  \"misses\": %llu,\n  \"bytes_read\": %llu,\n"
            "  \"read_seconds\": %.3f,\n  \"read_ahead\": %llu,\n  \"read_ahead_used\": %llu,\n"
            "  \"ahead_wait_seconds\": %.3f",
            (unsigned long long) s.requests, (unsigned long long) s.hits, (unsigned long long) s.misses,
            (unsigned long long) s.bytes_read, s.read_seconds, (unsigned long long) s.read_ahead,
            (unsigned long long) s.read_ahead_used, s.ahead_wait_seconds);
        if (!o.trace_out.empty() && hotset_trace_write(h, o.trace_out.c_str()) != 0) {
            die(hotset_last_error());
        }
        hotset_read_stats(h, &s);
        std::printf(",\n  \"tokens_traced\": %llu,\n  \"ubatches_not_traced\": %llu",
                    (unsigned long long) s.tokens_recorded, (unsigned long long) s.ubatches_skipped);
    }
    std::printf("\n}\n");

    llama_sampler_free(smpl);
    llama_free(ctx);
    if (g != nullptr) {
        hotset_llama_free(g);
        hotset_close(h);
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
