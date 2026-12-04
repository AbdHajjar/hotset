//! Any byte string must give a checked hardware profile or an error, never a
//! panic, and a profile that loads must answer every query.

#![no_main]

mod common;

use hotset_hw::Profile;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(profile) = Profile::load(&common::file("hw.toml", data)) {
        let _ = (profile.fingerprint(), profile.efficiency());
        for tier in &profile.tiers {
            let _ = (
                tier.gbps_at(1 << 20, 4),
                tier.peak_gbps(),
                tier.compute_rate(),
            );
        }
    }
});
