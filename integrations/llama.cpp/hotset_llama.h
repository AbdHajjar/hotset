// Runs llama.cpp's expert matmuls on hotset's slots through the eval
// callback, without changes to llama.cpp.
//
// At each `ffn_moe_topk-N` node the routed expert ids go to hotset_route,
// which makes the experts resident and returns their slots. Each expert
// matmul of block N then reads a slot-id tensor instead of the ids, and its
// stacked weight tensor points at the slot array. Router weights and expert
// biases still use the original ids, so outputs stay those of the model.
//
// With prefetch, after routing block N the wrapper runs the next MoE
// block's router on block N's router input and reads the experts it picks
// ahead (hotset_prefetch) while block N computes. Router weights are cached
// from the first graph, so the first micro-batch reads nothing ahead.
//
// Load the model with use_extra_bufts = false, so the expert tensors keep
// their GGUF layout. On a GPU, keep the expert weights in host memory (a
// tensor_buft_overrides entry for `\.ffn_(up|down|gate|gate_up)_exps\.weight`)
// and call hotset_llama_offload before creating the context: the expert
// matmuls then run on the device, on a copy of hotset's slots there.
// Prefetch reads nothing ahead then, since the router input is on the device.
#pragma once

#include "ggml-backend.h"
#include "hotset.h"

struct hotset_llama;
struct llama_model;

// Wraps an open hotset handle for a model with `n_blocks` blocks, reading
// predicted experts ahead when `prefetch` is set; the handle must outlive
// the wrapper.
hotset_llama * hotset_llama_new(hotset * h, int n_blocks, bool prefetch);

// Puts every block's cache slots, and staging the blocks share, in one
// buffer of `buft` and points the model's expert weights at it; after each
// routing the experts a device slot lacks are copied there from hotset's
// host slots. Call it once, before creating a context; false on failure,
// with the reason in hotset_llama_error.
bool hotset_llama_offload(hotset_llama * g, const struct llama_model * model, ggml_backend_buffer_type_t buft);

// Frees the wrapper and points the model's expert tensors back at their
// own data; free every context that used the callback first.
void hotset_llama_free(hotset_llama * g);

// The eval callback; pass the wrapper as cb_eval_user_data.
bool hotset_llama_eval(struct ggml_tensor * t, bool ask, void * user);

// Why the callback stopped a graph, or NULL. A stopped graph's outputs are
// not valid.
const char * hotset_llama_error(const hotset_llama * g);
