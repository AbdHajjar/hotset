//! Any byte string must give a layout or an error, never a panic or a hang.

#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = hotset_model::ModelLayout::from_bytes(&[data]);
});
