"""Copy a DFlash draft GGUF and give it its own output head: the target's output.weight,
dequantised to F16, so llama-quantize can then requantise the head for drafting only.
Copies fields and tensors the way gguf-py's gguf_new_metadata.py does.
  python add_draft_head.py DRAFT.gguf TARGET.gguf OUT.gguf   (gguf-py on sys.path)"""
import sys
import numpy as np
import gguf
from gguf.quants import dequantize

draft, target, out = sys.argv[1:4]
rd = gguf.GGUFReader(draft)
rt = gguf.GGUFReader(target)

head_t = next(t for t in rt.tensors if t.name == "output.weight")
head = dequantize(head_t.data, head_t.tensor_type).astype(np.float16)  # [n_vocab, n_embd]

arch = rd.fields[gguf.Keys.General.ARCHITECTURE].contents()
wr = gguf.GGUFWriter(out, arch, endianess=rd.endianess)
for field in rd.fields.values():
    if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
        continue
    val_type = field.types[0]
    sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
    wr.add_key_value(field.name, field.contents(), val_type, sub_type=sub_type)

for t in rd.tensors:
    wr.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
wr.add_tensor_info("output.weight", head.shape, head.dtype, head.nbytes, gguf.GGMLQuantizationType.F16)

wr.write_header_to_file()
wr.write_kv_data_to_file()
wr.write_ti_data_to_file()
for t in rd.tensors:
    wr.write_tensor_data(t.data, tensor_endianess=rd.endianess)
wr.write_tensor_data(head)
wr.close()
print("wrote", out, "head", head.shape)
