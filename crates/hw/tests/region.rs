//! Reserved regions committed one unit at a time.

use hotset_hw::{ALIGN, Region};

#[test]
fn only_committed_units_hold_bytes_and_recommits_keep_them() {
    let mut region = Region::reserve(4, 4 * ALIGN).unwrap();
    assert_eq!(region.len(), 4);
    assert!((0..4).all(|i| region.get(i).is_none()));

    region.commit(1).unwrap();
    region.commit(3).unwrap();
    let units = region.units_mut();
    assert_eq!(
        units.iter().map(Option::is_some).collect::<Vec<_>>(),
        [false, true, false, true]
    );
    for (i, unit) in units.into_iter().enumerate() {
        if let Some(unit) = unit {
            assert!(unit.iter().all(|&b| b == 0));
            unit.fill(u8::try_from(i).unwrap());
        }
    }
    region.commit(3).unwrap();
    assert!(region.get(3).unwrap().iter().all(|&b| b == 3));

    let base = region.as_ptr();
    assert_eq!(
        region.get(3).unwrap().as_ptr(),
        base.wrapping_add(3 * region.unit())
    );
}

#[test]
fn units_round_up_to_whole_pages() {
    let region = Region::reserve(2, ALIGN + 512).unwrap();
    assert!(region.unit() >= 2 * ALIGN);
    assert_eq!(region.unit() % ALIGN, 0);
    assert_eq!(region.as_ptr() as usize % ALIGN, 0);
}

#[test]
fn decommitted_units_lose_their_bytes_until_committed_again() {
    let mut region = Region::reserve(3, ALIGN).unwrap();
    region.commit(0).unwrap();
    region.commit(2).unwrap();
    region.units_mut()[2].as_mut().unwrap().fill(7);
    assert_eq!(region.committed(), 2);

    region.decommit(2).unwrap();
    region.decommit(1).unwrap();
    assert_eq!(region.committed(), 1);
    assert!(region.get(2).is_none());

    region.commit(2).unwrap();
    assert!(region.get(2).unwrap().iter().all(|&b| b == 0));
}
