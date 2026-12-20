#!/usr/bin/python3
"""make_r29_kept_patch.py [--write]

Builds the KEPT file of round 29 step 2, `recovery-src/r29-kept/dspark-favec-m6-row.patch`, from the candidate file as
measured (dry run by default). The registration (Part A, '#### Round 29 - step 2', section 5, 2026-12-10T12:29:41Z) says:
where the families of one file get different verdicts, the kept file carries only the rows kept. The verdicts
(tools/r29_verdict.py: 2026-12-10T13:33:58Z and 13:49:43Z): family 10 REJECTED on both M5 Pro nodes, family 11 KEPT on the
M6 b. So the kept file is the candidate `recovery-src/r29-candidate/dspark-favec-fleet-rows.patch` with ONE difference in
code: family 10's row for (q4_0, 128, 128) at the bucket (KV 2, batch 4) stays { 1, 4 }, the value the pristine table has.
Everything else is as measured - the family-11 row, the switch GGML_METAL_FA_VEC_CFG and the pick line - so a device of
family 11 can never tell the kept binary from the measured `defaults` binary. Only two comment blocks change with the row.

Checks (dry run and write): the pinned tree (a084485ad) and the pristine sha256 recorded with the candidate; the sha256 of the
candidate patch (the measured file); the candidate source equals the pristine file with the candidate patch applied; the kept
source differs from the candidate source in exactly one code line (comment lines aside); the kept patch, applied to the pristine
file, gives the kept source. Nothing here is a measurement: the kept file is checked by a local build and correctness run
(r29-local/run.sh with R29_LOCAL_BUNDLE_DIR and R29_LOCAL_CANDIDATE_PATCH), never by a new job.
"""
import hashlib
import os
import subprocess
import sys
import tempfile

ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
DEPS = ROOT + '/worktree/.deps/llama.cpp'
REL = 'ggml/src/ggml-metal/ggml-metal-tuning.cpp'
CAND = ROOT + '/recovery-src/r29-candidate'
OUT = ROOT + '/recovery-src/r29-kept'
CAND_NAME = 'dspark-favec-fleet-rows.patch'
CAND_SHA = '240a88ef037ee742dc1b7771a1421d0bc6b46b22124229f38bc4d173dfcbfec2'   # the measured file (Part B 12:52:45Z)
KEPT_NAME = 'dspark-favec-m6-row.patch'
ROW_PRISTINE = '    { { 10, GGML_TYPE_Q4_0, 128, 128, 2, 4 }, { 1, 4 } },'
ROW_CANDIDATE = '    { { 10, GGML_TYPE_Q4_0, 128, 128, 2, 4 }, { 2, 4 } },'


def git(*a):
    return subprocess.run(['git', '-C', DEPS] + list(a), check=True, capture_output=True).stdout


def replace_once(src, old, new, what):
    assert src.count(old) == 1, '%s: expected exactly one match, found %d' % (what, src.count(old))
    return src.replace(old, new)


def code(src):
    """The source without its comment lines."""
    return [l for l in src.split('\n') if not l.lstrip().startswith('//')]


def apply_on_pristine(pristine, patch_text):
    """git-applies a patch on the pristine file in a throw-away repository and returns the resulting file."""
    with tempfile.TemporaryDirectory() as t:
        subprocess.run(['git', 'init', '-q', t], check=True)
        path = os.path.join(t, REL)
        os.makedirs(os.path.dirname(path))
        open(path, 'w').write(pristine)
        p = os.path.join(t, 'p.patch')
        open(p, 'w').write(patch_text)
        chk = subprocess.run(['git', '-C', t, 'apply', '--check', p], capture_output=True)
        assert chk.returncode == 0, 'git apply --check failed: ' + chk.stderr.decode()[-800:]
        subprocess.run(['git', '-C', t, 'apply', p], check=True, capture_output=True)
        return open(path).read()


def main():
    write = '--write' in sys.argv
    pristine = git('show', 'HEAD:' + REL)
    sha = hashlib.sha256(pristine).hexdigest()
    assert git('rev-parse', '--short=9', 'HEAD').decode().strip() == 'a084485ad', 'the pinned tree moved'
    assert open(os.path.join(CAND, 'PRISTINE.sha256')).read().split()[0] == sha, 'the pristine file changed since the candidate was built'
    cand_patch = open(os.path.join(CAND, CAND_NAME)).read()
    cand_sha = hashlib.sha256(cand_patch.encode()).hexdigest()
    assert cand_sha == CAND_SHA, 'the candidate patch is not the measured file'
    cand_src = open(os.path.join(CAND, 'ggml-metal-tuning.cpp')).read()
    assert apply_on_pristine(pristine.decode(), cand_patch) == cand_src, 'the candidate source is not the pristine file plus the candidate patch'
    print('pristine %s at a084485ad: sha256 %s, %d lines' % (REL, sha, pristine.decode().count('\n')))
    print('candidate %s: sha256 %s, %d lines; = pristine + the candidate patch' % (CAND_NAME, cand_sha, cand_src.count('\n')))

    # ---- the one change in code: family 10's row keeps the pristine value; the comments say why -------------------
    src = replace_once(
        cand_src,
        '    // Skippy fleet round 29 (GPU family 10; step-1 sweeps job_nngn05ght82x1r9 / job_rhyhwa5v9kzyfcf): at the\n'
        '    // verify point (KV-length bucket 2, batch bucket 4) (2, 4) is the fastest configuration of the cell\n'
        '    // KV 3072, batch 8: +26.9 % / +27.8 % against (1, 4). A default in code; it stands with the in-situ\n'
        '    // verdict of step 2 only.\n'
        '    { { 10, GGML_TYPE_Q4_0, 128, 128, 2, 4 }, { 2, 4 } },\n',
        '    // Skippy fleet round 29 (GPU family 10): the step-1 sweeps (job_nngn05ght82x1r9 / job_rhyhwa5v9kzyfcf) found (2, 4)\n'
        '    // the fastest configuration of the cell KV 3072, batch 8 (+26.9 % / +27.8 % against (1, 4) on the kernel); in the\n'
        '    // full model (step 2, job_wc0j6qrwhvg361r / job_pcgbr895yd7a0yg) it is +0.888 % / +0.821 % - below the +1.0 % bar.\n'
        '    // The row keeps its value: nothing changes for family 10.\n'
        '    { { 10, GGML_TYPE_Q4_0, 128, 128, 2, 4 }, { 1, 4 } },\n',
        'family-10 row')
    src = replace_once(
        src,
        '    // Apple11 - M6 (Skippy fleet round 29: measured on the M6 b macmini-2x4jx1, step-1 sweep job_pcya51xp41nqvwr;\n'
        '    // (2, 4) is the fastest configuration of the cell KV 3072, batch 8, +81 % against the baseline (1, 1))\n',
        '    // Apple11 - M6 (Skippy fleet round 29: measured on the M6 b macmini-2x4jx1; step-1 sweep job_pcya51xp41nqvwr:\n'
        '    // (2, 4) is the fastest configuration of the cell KV 3072, batch 8, +81 % against the baseline (1, 1);\n'
        '    // step 2, job_xjjsta353h4x60f: +2.118 % in the full model, se 0.118 %, 6 of 6 pairs - kept)\n',
        'family-11 comment')

    # ---- what the kept file is, line by line ----------------------------------------------------------------
    c_p, c_c, c_k = code(pristine.decode()), code(cand_src), code(src)
    assert c_p.count(ROW_PRISTINE) == 1 and c_c.count(ROW_CANDIDATE) == 1, 'the family-10 row is not where it was'
    assert c_k.count(ROW_PRISTINE) == 1 and c_k.count(ROW_CANDIDATE) == 0, 'the family-10 row in the kept file'
    assert len(c_k) == len(c_c), 'the kept file must not add or remove a code line'
    changed = [(i, a, b) for i, (a, b) in enumerate(zip(c_c, c_k)) if a != b]
    assert changed == [(c_c.index(ROW_CANDIDATE), ROW_CANDIDATE, ROW_PRISTINE)], \
        'the kept file differs from the candidate in more than the family-10 row: %s' % changed[:4]
    row11 = [l for l in c_k if l.startswith('    { { 11, GGML_TYPE_Q4_0, 128, 128, 2, 4 }, { 2, 4 } },')]
    assert len(row11) == 1 and row11[0] in c_c, 'the family-11 row must be the measured one'

    with tempfile.TemporaryDirectory() as t:
        a, b = os.path.join(t, 'pristine.cpp'), os.path.join(t, 'ggml-metal-tuning.cpp')
        open(a, 'w').write(pristine.decode())
        open(b, 'w').write(src)
        d = subprocess.run(['diff', '-u', '--label', 'a/' + REL, '--label', 'b/' + REL, a, b], capture_output=True)
        assert d.returncode == 1, 'diff rc %s' % d.returncode
        patch = d.stdout.decode()
    assert patch.startswith('--- a/' + REL + '\n+++ b/' + REL + '\n'), patch[:200]
    assert apply_on_pristine(pristine.decode(), patch) == src, 'the kept patch does not reproduce the kept source'
    kept_sha = hashlib.sha256(patch.encode()).hexdigest()
    print('kept source: %d lines; differs from the candidate source in ONE code line (the family-10 row) and two comment blocks' % src.count('\n'))
    print('kept %s: sha256 %s, one file, %d lines; git apply --check OK on the pristine file' % (KEPT_NAME, kept_sha, patch.count('\n')))
    if not write:
        print('dry run OK - nothing written')
        return
    os.makedirs(OUT, exist_ok=True)
    kb, kp = os.path.join(OUT, 'ggml-metal-tuning.cpp'), os.path.join(OUT, KEPT_NAME)
    if os.path.exists(kb):
        assert open(kb).read() == src, 'the kept source on disk differs: update the registration first'
    if os.path.exists(kp):
        assert open(kp).read() == patch, 'the kept patch on disk differs: update the registration first'
    open(os.path.join(OUT, 'pristine.cpp'), 'w').write(pristine.decode())
    open(kb, 'w').write(src)
    open(kp, 'w').write(patch)
    open(os.path.join(OUT, 'KEPT.sha256'), 'w').write(
        '%s  %s  (the KEPT file of round 29 step 2, 13:49:43Z: the candidate with family 10\'s row left at { 1, 4 })\n'
        '%s  ../r29-candidate/%s  (the candidate as measured; bundle b4c2f1b83a40)\n'
        '%s  %s  (git HEAD a084485ad of worktree/.deps/llama.cpp)\n' % (kept_sha, KEPT_NAME, cand_sha, CAND_NAME, sha, REL))
    assert open(kp).read() == patch and hashlib.sha256(open(kb, 'rb').read()).hexdigest() == hashlib.sha256(src.encode()).hexdigest()
    print('WROTE %s (sha256 %s), ggml-metal-tuning.cpp, pristine.cpp, KEPT.sha256' % (kp, kept_sha))


if __name__ == '__main__':
    main()
