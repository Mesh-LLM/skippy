"""Experiment only: GGML_METAL_MM_ID_MIN_TOKENS overrides the token count at which MUL_MAT_ID
switches from the per-(token, expert) matvec path to the expert-grouped mul_mm_id path."""
import sys
p = sys.argv[1] + "/ggml/src/ggml-metal/ggml-metal-common.cpp"; s = open(p).read()
old = "    return has_simdgroup_mm && ne00 >= 64 && ne02 <= 1024 && ne21 >= 32;"
new = """    static const int64_t min_tokens = getenv("GGML_METAL_MM_ID_MIN_TOKENS") ? atoll(getenv("GGML_METAL_MM_ID_MIN_TOKENS")) : 32;
    return has_simdgroup_mm && ne00 >= 64 && ne02 <= 1024 && ne21 >= min_tokens;"""
assert old in s; s = s.replace(old, new, 1)
if "#include <cstdlib>" not in s: s = "#include <cstdlib>\n" + s
open(p, "w").write(s); print("mm_id knob added")
