//! Any byte string must give a checked plan or an error, never a panic.

#![no_main]

mod common;

use common::MODEL;
use hotset_plan::Plan;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Ok(mut plan) = serde_json::from_slice::<Plan>(data) else {
        return;
    };
    // Mutations never hit the model fingerprint, so set it to reach the
    // checks behind it.
    plan.model = MODEL.fingerprint.to_string();
    if plan.placement(&MODEL).is_ok() {
        let _ = hotset_plan::pin_list(&plan, &MODEL);
        let _ = hotset_plan::llama_cpp(&plan, &MODEL);
    }
});
