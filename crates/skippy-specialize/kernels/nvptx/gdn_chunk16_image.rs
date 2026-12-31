// SPDX-License-Identifier: Apache-2.0
// See gdn_chunk16_common.rs for authorship and packet layout.
#![no_std]
#![feature(abi_ptx, asm_experimental_arch)]

include!("gdn_chunk16_common.rs");
mod recurrence {
    include!("gdn_chunk16_recurrence.rs");
    use self::{project as project_state, update as update_state};
}
