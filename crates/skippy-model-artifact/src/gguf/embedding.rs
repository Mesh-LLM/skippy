use super::{
    GgufHeader, GgufType, align_offset, open_gguf_header, read_gguf_string, read_gguf_value_as_u32,
    read_tensor_infos, read_u32, skip_gguf_value,
};
use std::{io::Seek, path::Path};

const TOKEN_EMBD_TENSOR: &str = "token_embd.weight";
const OUTPUT_TENSOR: &str = "output.weight";

/// Bytes of the token embeddings when the model has no separate output head
/// (`output.weight`), so llama.cpp projects its output with
/// `token_embd.weight` too. The weights buffer then holds the embeddings for
/// the output projection, and the backend keeps another copy in a host buffer
/// for the input lookup: on a device whose memory is the system RAM, that copy
/// comes on top of the file's size. `Some(0)` for a model with its own output
/// head or without token embeddings; `None` when the header cannot be read.
/// Reads only the header and tensor-info tables.
pub fn scan_gguf_tied_output_embedding_bytes(path: &Path) -> Option<u64> {
    embedding_bytes(path, EmbeddingUse::TiedOutput)
}

/// Storage occupied by the input token table, including any alignment
/// padding up to the next tensor. Only the GGUF header and tensor directory
/// are read. A shard without this table contributes zero.
#[must_use]
pub fn scan_gguf_input_embedding_bytes(path: &Path) -> Option<u64> {
    embedding_bytes(path, EmbeddingUse::Input)
}

enum EmbeddingUse {
    Input,
    TiedOutput,
}

fn embedding_bytes(path: &Path, usage: EmbeddingUse) -> Option<u64> {
    let GgufHeader {
        file: mut f,
        n_tensors,
        n_kv,
    } = open_gguf_header(path)?;
    let file_len = f.get_ref().metadata().ok()?.len();
    let mut alignment = 32u32;
    for _ in 0..n_kv {
        let key = read_gguf_string(&mut f).ok()?;
        let vtype = GgufType::from_u32(read_u32(&mut f).ok()?)?;
        if key == "general.alignment" {
            if let Ok(Some(value)) = read_gguf_value_as_u32(&mut f, vtype) {
                alignment = value.max(1);
            }
        } else {
            skip_gguf_value(&mut f, vtype).ok()?;
        }
    }
    let tensors = read_tensor_infos(&mut f, n_tensors).ok()?;
    if matches!(usage, EmbeddingUse::TiedOutput)
        && tensors.iter().any(|tensor| tensor.name == OUTPUT_TENSOR)
    {
        return Some(0);
    }
    let data_start = align_offset(f.stream_position().ok()?, alignment);
    let data_len = file_len.checked_sub(data_start)?;
    let Some(input) = tensors
        .iter()
        .find(|tensor| tensor.name == TOKEN_EMBD_TENSOR)
    else {
        return Some(0);
    };
    let next_offset = tensors
        .iter()
        .map(|tensor| tensor.offset)
        .filter(|&offset| offset > input.offset)
        .min()
        .unwrap_or(data_len);
    if next_offset > data_len {
        return None;
    }
    next_offset.checked_sub(input.offset)
}
