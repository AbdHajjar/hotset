//! Any byte string must give a valid trace or an error, never a panic, and a
//! trace that reads must survive a write and read unchanged.

#![no_main]

use hotset_trace::jsonl;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(trace) = jsonl::read(data) {
        let mut text = Vec::new();
        jsonl::write(&mut text, &trace).expect("writing to a Vec");
        assert_eq!(jsonl::read(text.as_slice()).unwrap(), trace);
    }
});
