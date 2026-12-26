use super::{tests::model, *};
use crate::kernels::{
    entry::Entry,
    fp8_prefill,
    resident::projections::{ATTENTION, DOWN, GDN},
};
use std::collections::BTreeMap;

#[test]
fn every_large_weight_has_a_map_in_padding_that_nothing_else_uses() {
    let layout = model();
    let tensors = layout.objects.iter().map(|o| (o.layer, o.tensor, o.region));
    let mut maps = BTreeMap::new();
    for map in WeightsLayout::fp8_large_map_slots(tensors).unwrap() {
        assert!(map.region.offset().is_multiple_of(64));
        assert_eq!(map.region.bytes(), 128);
        assert!(map.region.offset() + 128 <= layout.bytes);
        for object in &layout.objects {
            map.region.disjoint(object.region).unwrap();
        }
        for &(other, _) in maps.values() {
            map.region.disjoint(other).unwrap();
        }
        let key = (map.layer, map.tensor);
        assert!(maps.insert(key, (map.region, map.shape)).is_none());
    }
    // Four projections of each GDN and attention layer, and the down projection of
    // the FP8 MLPs: 48 * 3 + 16 * 4 + 8.
    assert_eq!(maps.len(), 216);
    let shape = |tensor: Tensor, layer| match tensor.spec(Some(layer)).unwrap().3 {
        &[channels, width] => [channels, width],
        other => panic!("{other:?}"),
    };
    for layer in 0..LAYERS {
        let (projections, output) = match Layer::at(layer) {
            Layer::Gdn => (&GDN[..], Tensor::GdnOut),
            Layer::Attention => (&ATTENTION[..], Tensor::Out),
        };
        let down = (layer >= NVFP4_LAYERS).then_some(DOWN.weights[0]);
        let weights = projections.iter().map(|p| p.weights[0]);
        for weight in weights.chain([output]).chain(down) {
            let [channels, width] = shape(weight, layer);
            for rows in [512, 1024, 2048] {
                let (entry, _) = fp8_prefill::projection([rows, channels, width], true);
                assert_eq!(entry, Entry::Fp8TmaProducer);
            }
            assert_eq!(maps[&(layer, weight)].1, [channels, width]);
        }
    }
}

#[test]
fn missing_padding_is_an_error_instead_of_overwriting_weight_bytes() {
    use Tensor as T;
    let layout = model();
    let tensors = layout
        .objects
        .iter()
        .filter(|o| {
            !matches!(
                o.tensor,
                T::GateInput
                    | T::GateWeight
                    | T::UpInput
                    | T::UpWeight
                    | T::DownInput
                    | T::DownWeight
            )
        })
        .map(|o| (o.layer, o.tensor, o.region));
    assert!(WeightsLayout::fp8_large_map_slots(tensors).is_err());
}
