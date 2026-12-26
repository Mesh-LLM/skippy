//! The recurrent (GDN) layers and the record that restores their state.
mod convolution;
mod gates;
mod launch;
mod record;

pub(super) use record::GdnRecord;

use super::resident;
