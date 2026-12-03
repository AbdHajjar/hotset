//! Any byte string must give a pack index or an error, never a panic or a hang.

#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = hotset_pack::Pack::parse(data);
    // Mutations almost never keep the index hash valid, so also parse a copy
    // whose footer hash matches the claimed index, to reach the index checks.
    if data.len() >= 104 {
        let index_len = u64::from_le_bytes(data[48..56].try_into().unwrap());
        let Some(end) = usize::try_from(index_len).ok().and_then(|n| n.checked_add(64)) else {
            return;
        };
        let footer = data.len() - 40;
        if end <= footer {
            let mut fixed = data.to_vec();
            let hash = blake3::hash(&data[..end]);
            fixed[footer..footer + 32].copy_from_slice(hash.as_bytes());
            let _ = hotset_pack::Pack::parse(&fixed);
        }
    }
});
