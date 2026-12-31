//! The Q4 copies of the draft's two MLP matrices. They are packed from the Q8 ones once,
//! and serve the proposals that follow the first one of a round.
pub(in crate::kernels) mod pack;

use super::{ACT, GATE_UP, H, Plane};
use crate::kernels::resident::Region;
use anyhow::Result;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::kernels) enum Projection {
    GateUp,
    Down,
}

impl Projection {
    pub(in crate::kernels) const fn shape(self) -> [usize; 2] {
        match self {
            Self::GateUp => [GATE_UP, H],
            Self::Down => [H, ACT],
        }
    }

    pub(in crate::kernels) const fn planes(self) -> [Plane; 2] {
        match self {
            Self::GateUp => [Plane::PostNorm, Plane::GateUp],
            Self::Down => [Plane::Activation, Plane::Down],
        }
    }

    pub(in crate::kernels) const fn groups(self) -> usize {
        let [n, k] = self.shape();
        n * k / 64
    }

    pub(in crate::kernels) const fn source_bytes(self) -> usize {
        // 64 signed Q8 codes, two FP16 scales.
        self.groups() * 68
    }

    pub(in crate::kernels) const fn code_bytes(self) -> usize {
        self.groups() * 32
    }

    pub(in crate::kernels) const fn packed_bytes(self) -> usize {
        // 64 signed Q4 codes, one FP16 scale.
        self.groups() * 34
    }

    pub(in crate::kernels) fn region(self) -> Result<Region> {
        let offset = match self {
            Self::GateUp => 0,
            Self::Down => Self::GateUp.packed_bytes(),
        };
        Region::new(offset, self.packed_bytes(), PACKED_BYTES)
    }
}

/// Bytes of both packed matrices.
pub(in crate::kernels) const PACKED_BYTES: usize =
    Projection::GateUp.packed_bytes() + Projection::Down.packed_bytes();

#[cfg(test)]
mod tests {
    use super::pack::Staging;
    use super::*;
    use crate::kernels::resident::draft::DraftPlan;

    #[test]
    fn packing_fits_the_planes_it_stages_through() {
        assert_eq!(PACKED_BYTES, 142_049_280);
        let narrow = DraftPlan::new().unwrap();
        let up = Projection::GateUp.region().unwrap();
        let down = Projection::Down.region().unwrap();
        up.disjoint(down).unwrap();
        assert_eq!(up.bytes(), 94_699_520);
        assert_eq!(down.offset(), up.bytes());
        assert_eq!(down.bytes(), 47_349_760);
        for p in [Projection::GateUp, Projection::Down] {
            let [n, k] = p.shape();
            assert!(n.is_multiple_of(4));
            assert!(k.is_multiple_of(128));
            assert!(p.groups().is_multiple_of(Staging::GROUPS));
            assert!(p.code_bytes().is_multiple_of(256));
            assert_eq!(p.source_bytes(), n * k + n * (k / 32) * 2);
            assert_eq!(p.packed_bytes(), p.code_bytes() + 2 * p.groups());
            let [input, output] = p.planes().map(|name| narrow.region(name).unwrap());
            let scratch = narrow.region(Plane::HeadRaw).unwrap();
            let identity = narrow.region(Plane::Identity).unwrap();
            assert!(input.bytes() >= 2 * k && output.bytes() >= 2 * n);
            assert!(scratch.bytes() >= 4 * n && identity.bytes() >= 4 * n);
            scratch.disjoint(input).unwrap();
            scratch.disjoint(output).unwrap();
            scratch.disjoint(identity).unwrap();
        }
    }
}
