use skippy_protocol::StageConfig;
use skippy_runtime::BackendDeviceType;

pub(super) fn cuda_kv(config: &StageConfig) -> bool {
    if !cfg!(target_os = "linux") || config.n_gpu_layers == 0 || config.kv_offload == Some(false) {
        return false;
    }
    if let Some(device) = &config.selected_device {
        return device.backend_device.starts_with("CUDA");
    }
    let Ok(devices) = skippy_runtime::backend_devices() else {
        return false;
    };
    let mut gpus = devices
        .iter()
        .filter(|d| {
            matches!(
                d.device_type,
                BackendDeviceType::Gpu | BackendDeviceType::IntegratedGpu
            )
        })
        .peekable();
    gpus.peek().is_some() && gpus.all(|d| d.name.starts_with("CUDA"))
}

pub(super) fn destination(bytes: usize, prepare: bool) -> Vec<u8> {
    let mut payload = vec![0; bytes];
    if prepare {
        // A zero allocation can be backed by lazy pages. Fault them in
        // before CUDA starts the series of per-layer device copies.
        for byte in std::hint::black_box(payload.as_mut_slice())
            .iter_mut()
            .step_by(4096)
        {
            *byte = 0;
        }
    }
    payload
}

// Leave room for a short continuation without growing the allocation on
// every export. Charge the rounded size before touching any new pages.
pub(super) fn capacity(bytes: usize, spare: Option<&mut Vec<u8>>) -> usize {
    let Some(spare) = spare else { return bytes };
    let rounded = bytes
        .checked_next_multiple_of(2 << 20)
        .filter(|&n| n - bytes <= bytes / 64)
        .unwrap_or(bytes);
    if spare.capacity() != rounded {
        *spare = Vec::new();
    }
    rounded
}

pub(super) fn take(bytes: usize, capacity: usize, spare: Option<&mut Vec<u8>>) -> Vec<u8> {
    let Some(spare) = spare else {
        return destination(bytes, false);
    };
    let mut buffer = std::mem::take(spare);
    if buffer.capacity() < capacity {
        buffer = destination(capacity, true);
    }
    buffer.resize(bytes, 0);
    buffer
}

pub(super) fn recycle(
    spare: &mut Vec<u8>,
    payload: skippy_cache::ExactStatePayload,
    available: u64,
) {
    if let skippy_cache::ExactStatePayload::KvRecurrent { kv, .. } = payload
        && let Some(bytes) = kv.into_unique_inline()
        && bytes.capacity() as u64 <= available
    {
        *spare = bytes;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use skippy_cache::ExactStatePayload;

    #[test]
    fn discard_an_unsuitable_buffer_before_reserving_the_next_export() {
        let mut spare = Vec::with_capacity(4096);
        assert_eq!(capacity(8192, Some(&mut spare)), 8192);
        assert_eq!(spare.capacity(), 0);
        assert_eq!(capacity(4096, None), 4096);
    }

    #[test]
    fn only_recycle_private_allocations_within_remaining_budget() {
        let mut spare = Vec::new();
        let page = || ExactStatePayload::kv_recurrent(Vec::with_capacity(4096), vec![]);
        let shared = page();
        let alias = shared.clone();
        recycle(&mut spare, shared, 4096);
        assert_eq!(spare.capacity(), 0);
        recycle(&mut spare, alias, 4095);
        assert_eq!(spare.capacity(), 0);
        recycle(&mut spare, page(), 4096);
        assert_eq!(spare.capacity(), 4096);
    }
}
