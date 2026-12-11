#!/usr/bin/python3
"""make_r29_patch.py [--write]

Builds the round-29 step-2 candidate `recovery-src/r29-candidate/dspark-favec-fleet-rows.patch` from the pristine
tuning file of the pinned tree (dry run by default). Registered in Part A of record/FLEET.md ('#### Round 29 - step 2',
2026-12-10T12:29:41Z) before this tool existed:

  (a) family 10's exact row for (q4_0, 128, 128) at the bucket (KV 2, batch 4): { 1, 4 } -> { 2, 4 };
      one new family-11 row { { 11, GGML_TYPE_Q4_0, 128, 128, 2, 4 }, { 2, 4 } } at the end of the table;
  (b) the switch GGML_METAL_FA_VEC_CFG=<Q>,<NE>, acting on that lookup key only; proof line FA_VEC_CFG q=<Q> ne=<NE>;
  (c) one FA_VEC_PICK line per distinct lookup key and process.

The pristine file is read from git (HEAD of worktree/.deps/llama.cpp = a084485ad; no patch of the queue or of the
stack touches it) and its sha256 is checked. Every replacement must match exactly once. The patch is a unified diff
with the repository's a/ b/ labels, and `git apply --check` must pass on the pinned tree.
"""
import hashlib
import os
import subprocess
import sys

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
DEPS = ROOT + '/worktree/.deps/llama.cpp'
REL = 'ggml/src/ggml-metal/ggml-metal-tuning.cpp'
OUT = ROOT + '/recovery-src/r29-candidate'
PRISTINE_SHA = None   # printed and checked against the file written last time, when it exists


def git(*a):
    return subprocess.run(['git', '-C', DEPS] + list(a), check=True, capture_output=True).stdout


def replace_once(src, old, new, what):
    assert src.count(old) == 1, '%s: expected exactly one match, found %d' % (what, src.count(old))
    return src.replace(old, new)


def main():
    write = '--write' in sys.argv
    pristine = git('show', 'HEAD:' + REL)
    sha = hashlib.sha256(pristine).hexdigest()
    assert git('rev-parse', '--short=9', 'HEAD').decode().strip() == 'a084485ad', 'the pinned tree moved'
    assert open(os.path.join(DEPS, REL), 'rb').read() == pristine, 'the working copy of the tuning file is not pristine'
    psha = os.path.join(OUT, 'PRISTINE.sha256')
    if os.path.exists(psha):
        assert open(psha).read().split()[0] == sha, 'the pristine file changed since the patch was built'
    src = pristine.decode()
    print('pristine %s at a084485ad: sha256 %s, %d lines' % (REL, sha, src.count('\n')))

    # ---- (a) the rows ---------------------------------------------------------------------
    src = replace_once(
        src,
        '    { { 10, GGML_TYPE_Q4_0, 128, 128, 2, 4 }, { 1, 4 } },\n',
        '    // Skippy fleet round 29 (GPU family 10; step-1 sweeps job_nngn05ght82x1r9 / job_rhyhwa5v9kzyfcf): at the\n'
        '    // verify point (KV-length bucket 2, batch bucket 4) (2, 4) is the fastest configuration of the cell\n'
        '    // KV 3072, batch 8: +26.9 % / +27.8 % against (1, 4). A default in code; it stands with the in-situ\n'
        '    // verdict of step 2 only.\n'
        '    { { 10, GGML_TYPE_Q4_0, 128, 128, 2, 4 }, { 2, 4 } },\n',
        'family-10 row')
    last = '    { { 10, GGML_TYPE_Q8_0, 576, 512, 2, 1 }, { 4, 4 } },\n};\n'
    src = replace_once(
        src,
        last,
        '    { { 10, GGML_TYPE_Q8_0, 576, 512, 2, 1 }, { 4, 4 } },\n'
        '    // Apple11 - M6 (Skippy fleet round 29: measured on the M6 b macmini-2x4jx1, step-1 sweep job_pcya51xp41nqvwr;\n'
        '    // (2, 4) is the fastest configuration of the cell KV 3072, batch 8, +81 % against the baseline (1, 1))\n'
        '    { { 11, GGML_TYPE_Q4_0, 128, 128, 2, 4 }, { 2, 4 } },\n'
        '};\n',
        'family-11 row')

    # ---- includes -------------------------------------------------------------------------
    src = replace_once(src,
                       '#include <cstddef>\n#include <cstring>\n#include <iterator>\n',
                       '#include <cstddef>\n#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n#include <iterator>\n#include <mutex>\n',
                       'includes')

    # ---- (b) + (c): the switch and the pick line -------------------------------------------
    src = replace_once(
        src,
        'fa_vec_cfg_t fa_vec_pick(int gpu_family, int dtype, int dk, int dv, int64_t ne11, int64_t ne01) {\n'
        '    if (g_override_set) {\n'
        '        return g_override_cfg;\n'
        '    }\n'
        '\n'
        '    const fa_vec_cfg_t baseline = fa_vec_baseline_cfg(dk, dv);\n'
        '\n'
        '    const int ne11_b = fa_vec_ne11_bucket(ne11);\n'
        '    if (ne11_b == 0) {\n'
        '        return baseline;  // short KV: attention is a small slice of the step, left to baseline\n'
        '    }\n'
        '\n'
        '    const int ne01_b = fa_vec_ne01_bucket(ne01);\n'
        '\n'
        '    fa_vec_key_t k{};\n'
        '    k.family = (int8_t) gpu_family;\n'
        '    k.dtype  = (int8_t) dtype;\n'
        '    k.dk     = (int16_t) dk;\n'
        '    k.dv     = (int16_t) dv;\n'
        '    k.ne11_b = (int8_t) ne11_b;\n'
        '    k.ne01_b = (int8_t) ne01_b;\n'
        '\n'
        '    // exact bucket, then the ne01 domain default (ne11 collapsed)\n'
        '    if (auto * c = find_cfg(fa_vec_tuned_table, std::size(fa_vec_tuned_table), k)) {\n'
        '        return *c;\n'
        '    }\n'
        '    k.ne11_b = FA_VEC_NE11_DEFAULT;\n'
        '    k.ne01_b = (ne01_b == 0) ? FA_VEC_DOMAIN_DECODE : FA_VEC_DOMAIN_BATCH;\n'
        '    if (auto * c = find_cfg(fa_vec_tuned_table, std::size(fa_vec_tuned_table), k)) {\n'
        '        return *c;\n'
        '    }\n'
        '\n'
        '    return baseline;\n'
        '}\n',
        r'''// Skippy fleet round 29, step 2: the measurement switch GGML_METAL_FA_VEC_CFG=<Q>,<NE>. It acts on ONE lookup
// key - the key of the round-29 rows: q4_0, head 128, KV-length bucket 2, batch bucket 4 - so that a run forced to
// the configuration the table gave before the round repeats that behaviour at every lookup; every other lookup keeps
// the table's answer. Unset or empty: nothing changes. Q and NE must be one of the instantiated values.
struct fa_vec_switch_t {
    bool         set = false;
    fa_vec_cfg_t cfg = { 1, 1 };

    fa_vec_switch_t() {   // read once per process
        const char * e = getenv("GGML_METAL_FA_VEC_CFG");
        if (!e || !e[0]) {
            return;
        }
        int q = 0, ne = 0;
        char tail = 0;
        if (sscanf(e, " %d , %d %c", &q, &ne, &tail) == 2 &&
            (q == 1 || q == 2 || q == 4) && (ne == 1 || ne == 2 || ne == 4)) {
            cfg = { (int8_t) q, (int8_t) ne };
            set = true;
        } else {
            fprintf(stderr, "FA_VEC_SWITCH_INVALID value='%s' (ignored: expected <Q>,<NE>, each one of 1, 2, 4)\n", e);
        }
    }
};

// One line per distinct lookup key and process: the configuration a run picked and by which rule. Print-only
// evidence, so that a default in the table can prove itself (it carries no knob and so no knob line).
static void fa_vec_log_pick(const fa_vec_key_t & k, const fa_vec_cfg_t & c, const char * src) {
    static std::mutex                mu;
    static std::vector<fa_vec_key_t> seen;   // a process looks up a handful of keys
    std::lock_guard<std::mutex>      lock(mu);
    for (const auto & s : seen) {
        if (memcmp(&s, &k, sizeof(k)) == 0) {
            return;
        }
    }
    seen.push_back(k);
    fprintf(stderr, "FA_VEC_PICK fam=%d type=%s dk=%d dv=%d kvb=%d qb=%d q=%d ne=%d src=%s\n",
            (int) k.family, ggml_type_name((enum ggml_type) k.dtype), (int) k.dk, (int) k.dv,
            (int) k.ne11_b, (int) k.ne01_b, (int) c.Q, (int) c.NE, src);
}

fa_vec_cfg_t fa_vec_pick(int gpu_family, int dtype, int dk, int dv, int64_t ne11, int64_t ne01) {
    if (g_override_set) {
        return g_override_cfg;
    }

    static const fa_vec_switch_t sw;   // GGML_METAL_FA_VEC_CFG, read once per process

    const fa_vec_cfg_t baseline = fa_vec_baseline_cfg(dk, dv);

    const int ne11_b = fa_vec_ne11_bucket(ne11);
    const int ne01_b = fa_vec_ne01_bucket(ne01);

    fa_vec_key_t k{};
    k.family = (int8_t) gpu_family;
    k.dtype  = (int8_t) dtype;
    k.dk     = (int16_t) dk;
    k.dv     = (int16_t) dv;
    k.ne11_b = (int8_t) ne11_b;
    k.ne01_b = (int8_t) ne01_b;

    if (ne11_b == 0) {
        fa_vec_log_pick(k, baseline, "baseline");
        return baseline;  // short KV: attention is a small slice of the step, left to baseline
    }

    if (sw.set && dtype == GGML_TYPE_Q4_0 && dk == 128 && dv == 128 && ne11_b == 2 && ne01_b == 4) {
        static bool once = false;   // the proof line of the switch, the first time it acts in the process
        if (!once) {
            once = true;
            fprintf(stderr, "FA_VEC_CFG q=%d ne=%d\n", (int) sw.cfg.Q, (int) sw.cfg.NE);
        }
        fa_vec_log_pick(k, sw.cfg, "switch");
        return sw.cfg;
    }

    // exact bucket, then the ne01 domain default (ne11 collapsed)
    if (auto * c = find_cfg(fa_vec_tuned_table, std::size(fa_vec_tuned_table), k)) {
        fa_vec_log_pick(k, *c, "row");
        return *c;
    }
    fa_vec_key_t kd = k;
    kd.ne11_b = FA_VEC_NE11_DEFAULT;
    kd.ne01_b = (ne01_b == 0) ? FA_VEC_DOMAIN_DECODE : FA_VEC_DOMAIN_BATCH;
    if (auto * c = find_cfg(fa_vec_tuned_table, std::size(fa_vec_tuned_table), kd)) {
        fa_vec_log_pick(k, *c, "default");
        return *c;
    }

    fa_vec_log_pick(k, baseline, "baseline");
    return baseline;
}
''',
        'fa_vec_pick')

    # ---- the patch ------------------------------------------------------------------------
    os.makedirs(OUT, exist_ok=True)
    a, b = os.path.join(OUT, 'pristine.cpp'), os.path.join(OUT, 'ggml-metal-tuning.cpp')
    if os.path.exists(b):
        assert open(b).read() == src, 'the candidate source changed since it was built (update the registration first)'
    patch = os.path.join(OUT, 'dspark-favec-fleet-rows.patch')
    print('candidate source: %d lines (pristine %d)' % (src.count('\n'), pristine.decode().count('\n')))
    if not write:
        print('dry run OK - every replacement matched once; nothing written')
        return
    open(a, 'w').write(pristine.decode())
    open(b, 'w').write(src)
    d = subprocess.run(['diff', '-u', '--label', 'a/' + REL, '--label', 'b/' + REL, a, b], capture_output=True)
    assert d.returncode == 1, 'diff rc %s' % d.returncode
    text = d.stdout.decode()
    assert text.startswith('--- a/' + REL + '\n+++ b/' + REL + '\n'), text[:200]
    open(patch, 'w').write(text)
    chk = subprocess.run(['git', '-C', DEPS, 'apply', '--check', patch], capture_output=True)
    assert chk.returncode == 0, 'git apply --check failed: ' + chk.stderr.decode()[-800:]
    open(psha, 'w').write(sha + '  ' + REL + ' (git HEAD a084485ad of worktree/.deps/llama.cpp)\n')
    print('WROTE %s: sha256 %s, %s, %d lines; git apply --check OK on the pinned tree' % (
        patch, hashlib.sha256(text.encode()).hexdigest(), 'one file', text.count('\n')))


if __name__ == '__main__':
    main()
