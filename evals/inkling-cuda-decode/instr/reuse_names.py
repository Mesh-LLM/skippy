#!/usr/bin/env python3
"""Label llama's per-input graph reuse decisions with the input's type (kit-only instrumentation): with
LLAMA_GRAPH_RESULT_DEBUG=2 each input prints `graph reuse input <type> = <0|1>` instead of `placeholder`."""
import sys
p = sys.argv[1] + "/src/llama-graph.cpp"
s = open(p).read()
old = '''            LLAMA_LOG_DEBUG("%s: can_reuse = %d\\n", "placeholder", cur);'''
assert s.count(old) == 1, "reuse log anchor not found"
s = s.replace(old, '''            LLAMA_LOG_DEBUG("graph reuse input %s = %d\\n", typeid(*input).name(), cur);''')
if "#include <typeinfo>" not in s:
    s = "#include <typeinfo>\n" + s
old2 = '''            LLAMA_LOG_DEBUG("%s: cannot reuse graph due to incompatible graph parameters\\n", __func__);'''
assert s.count(old2) == 1
s = s.replace(old2, '''            LLAMA_LOG_DEBUG("graph reuse params = 0 (n_tokens %u -> %u, n_outputs %d -> %d)\\n",
                    this->params.ubatch.n_tokens, params.ubatch.n_tokens, this->params.n_outputs, params.n_outputs);''')
open(p, "w").write(s)
print("reuse names added")
