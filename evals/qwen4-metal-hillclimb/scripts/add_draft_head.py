"""Copy a DFlash draft GGUF and give it its own output head: the target's output.weight,
dequantised to F16, so llama-quantize can then requantise the head for drafting only.
  python add_draft_head.py DRAFT.gguf TARGET.gguf OUT.gguf   (gguf-py on sys.path)"""
import sys
import numpy as np
import gguf
from gguf.quants import dequantize

draft, target, out = sys.argv[1:4]
rd = gguf.GGUFReader(draft); rt = gguf.GGUFReader(target)
head = next(t for t in rt.tensors if t.name == "output.weight")
w = dequantize(head.data, head.tensor_type).astype(np.float16)   # [n_vocab, n_embd]
arch = bytes(rd.fields["general.architecture"].parts[rd.fields["general.architecture"].data[0]]).decode()
wr = gguf.GGUFWriter(out, arch)
for name, f in rd.fields.items():
    if name.startswith("GGUF.") or name == "general.architecture":
        continue
    vt = f.types[0]
    if vt == gguf.GGUFValueType.ARRAY:
        sub = f.types[-1]
        if sub == gguf.GGUFValueType.STRING:
            val = [bytes(f.parts[i]) for i in f.data]
        else:
            val = [f.parts[i].tolist()[0] for i in f.data]
        wr.add_array(name, val) if sub != gguf.GGUFValueType.STRING else wr.add_array(name, [v.decode("utf-8", "replace") for v in val])
    elif vt == gguf.GGUFValueType.STRING:
        wr.add_string(name, bytes(f.parts[f.data[0]]).decode("utf-8", "replace"))
    else:
        wr.add_key_value(name, f.parts[f.data[0]].tolist()[0], vt)
for t in rd.tensors:
    wr.add_tensor(t.name, t.data, raw_shape=list(reversed([int(x) for x in t.shape])), raw_dtype=t.tensor_type)
wr.add_tensor("output.weight", w)
wr.write_header_to_file(); wr.write_kv_data_to_file(); wr.write_tensors_to_file(); wr.close()
print("wrote", out, "head", w.shape)
