//! Any byte string must give a valid trace or an error, never a panic, and a
//! trace that reads must survive a write and read unchanged.

#![no_main]

use hotset_trace::hst;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(trace) = hst::read_bytes(data) {
        let mut bytes = Vec::new();
        hst::write_to(&mut bytes, &trace).expect("a trace that reads is valid");
        assert_eq!(hst::read_bytes(&bytes).unwrap(), trace);
    }
});
