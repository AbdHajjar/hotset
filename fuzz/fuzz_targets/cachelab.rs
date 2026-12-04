//! Any byte string must give a trace or an error from the moe-cache-lab
//! importer, never a panic.

#![no_main]

mod common;

use common::MODEL;
use hotset_trace::import::cachelab;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = cachelab::import(&[common::file("routing.jsonl", data)], &MODEL);
});
