//! Any byte string must give a trace or an error from the Megatron importer,
//! never a panic.

#![no_main]

mod common;

use common::MODEL;
use hotset_trace::import::megatron;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = megatron::import(&common::file("router_trace_rank0.jsonl", data), &MODEL);
});
