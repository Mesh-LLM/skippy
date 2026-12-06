"""Write a llama-quantize --tensor-type-file that keeps every tensor at its current type except
the Q8_0 dense weights (-> DENSE_TYPE) and the output head (-> HEAD_TYPE).
  python3 requant_types.py HEADER.json DENSE_TYPE HEAD_TYPE OUT.txt"""
import json, re, sys
hdr, dense_t, head_t, out = sys.argv[1:5]
tensors = json.load(open(hdr))["tensors"]
lines = []
for name, dims, t in tensors:
    if name == "output.weight":
        new = head_t
    elif t == "Q8_0" and "_exps" not in name and not name.startswith("token_embd"):
        new = dense_t
    else:
        new = t
    lines.append("^%s$=%s" % (re.escape(name), new.lower()))
open(out, "w").write("\n".join(lines) + "\n")
print("types for", len(lines), "tensors ->", out)
