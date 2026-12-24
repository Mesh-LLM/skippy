use super::*;

#[test]
fn all_finite_half_values_and_their_rounding_boundaries() {
    for word in 0_u16..=u16::MAX {
        if word & 0x7c00 == 0x7c00 {
            assert!(unpack_scale(word).is_err());
            continue;
        }
        let x = unpack_scale(word).unwrap();
        assert_eq!(pack_scale(x).unwrap(), word);
        if word < 0x7bff {
            let y = unpack_scale(word + 1).unwrap();
            assert!(x < y);
            assert_eq!(pack_scale((x + y) * 0.5).unwrap(), word + (word & 1));
        }
    }
    for bad in [
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -65536.0,
        65536.0,
    ] {
        assert!(pack_scale(bad).is_err());
    }
    assert_eq!(unpack_scale(0x3c00).unwrap(), 1.0);
    assert_eq!(unpack_scale(0xbc00).unwrap(), -1.0);
    assert_eq!(unpack_scale(0x7bff).unwrap(), 65_504.0);
    assert_eq!(unpack_scale(1).unwrap(), 2.0_f32.powi(-24));
}

#[test]
fn nibbles_are_low_first_and_each_half_uses_its_own_scale() {
    let mut codes = [0; 64];
    let mut output = [0; 32];
    for i in 0..32 {
        codes[i] = ((i as i8 % 16 - 8) * 2) as u8;
        codes[32 + i] = (-(i as i8 % 16 - 8)) as u8;
    }
    let bits = pack_group(&codes, [0x3800, 0xbc00], &mut output).unwrap();
    assert_eq!(bits, 0x3c00);
    assert_eq!(
        output,
        [0x98, 0xba, 0xdc, 0xfe, 0x10, 0x32, 0x54, 0x76]
            .repeat(4)
            .as_slice()
    );
    assert_eq!(
        pack_group(&codes, [0xb800, 0x3c00], &mut output).unwrap(),
        0xbc00
    );
    assert_eq!(code(0.5, 1.0), 0);
    assert_eq!(code(-1.5, 1.0), -2);
    assert_eq!(code(100.0, 1.0), 7);
    assert_eq!(code(-100.0, 1.0), -8);
}

#[test]
fn zero_subnormal_and_malformed_groups() {
    let mut out = [255; 32];
    assert_eq!(pack_group(&[128; 64], [0; 2], &mut out).unwrap(), 0);
    assert_eq!(out, [0; 32]);
    assert_eq!(pack_group(&[1; 64], [1; 2], &mut out).unwrap(), 0x8001);
    assert_eq!(out, [255; 32]);
    assert!(pack_group(&[128; 64], [0x7bff; 2], &mut out).is_err());
    assert!(pack_group(&[0; 64], [0xfc00, 0], &mut out).is_err());
    assert!(pack_group(&[0; 64], [0, 0x7e00], &mut out).is_err());
}

#[test]
fn staging_visits_both_endpoints_and_rejects_an_incomplete_input() {
    let mut s = Staging::new();
    s.q8[0] = 128;
    *s.q8.last_mut().unwrap() = 64;
    s.q8_scales[1] = 0x3c;
    *s.q8_scales.last_mut().unwrap() = 0x3c;
    s.pack().unwrap();
    let zero = |scale: &&[u8; 2]| **scale == [0, 0];
    let zeros = s.q4_scales.as_chunks::<2>().0.iter().filter(zero).count();
    assert_eq!(zeros, Staging::GROUPS - 2);
    assert_eq!(s.q4[0], 8);
    assert_eq!(*s.q4.last().unwrap(), 0x80);
    assert_eq!(&s.q4_scales[..2], &0x4c00_u16.to_le_bytes());
    assert_eq!(
        &s.q4_scales[s.q4_scales.len() - 2..],
        &0xc800_u16.to_le_bytes()
    );
    s.q8_scales.pop();
    assert!(s.pack().is_err());
}

#[test]
fn every_split_between_threads_packs_the_same_bytes() {
    let mut stage = Staging::new();
    for (i, byte) in stage.q8.iter_mut().enumerate() {
        *byte = i.wrapping_mul(37).wrapping_add(i / 64) as u8;
    }
    for (i, scale) in stage
        .q8_scales
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .enumerate()
    {
        let word = (i * 71 % 0x6400) as u16;
        *scale = word.to_le_bytes();
    }
    let sources = (stage.q8.clone(), stage.q8_scales.clone());
    stage.parallelism = NonZeroUsize::MIN;
    stage.pack().unwrap();
    let packed = (stage.q4.clone(), stage.q4_scales.clone());
    for n in [3, 8, 24] {
        stage.parallelism = NonZeroUsize::new(n).unwrap();
        stage.q4.fill(0);
        stage.q4_scales.fill(255);
        stage.pack().unwrap();
        assert_eq!(stage.q4, packed.0);
        assert_eq!(stage.q4_scales, packed.1);
        assert_eq!(stage.q8, sources.0);
        assert_eq!(stage.q8_scales, sources.1);
    }
    *stage.q8_scales.last_mut().unwrap() = 0x7c;
    assert!(stage.pack().is_err());
}
