#!/usr/bin/python3
"""Print one layer's ordered op groups of a LOCAL NODEPROF log (diagnostic of 2026-12-12).
usage: nodeprof_layer.py <server log> <compute> <layer a> <layer b>   (from the first group named *-<a> to the first named *-<b>)"""
import re, sys, subprocess
ROOT = '/Users/jdumay/skippy-fleet-hillclimb'
h = open(ROOT + '/sync-main/.deps/llama.cpp/ggml/include/ggml.h').read()
i = h.index('enum ggml_op {'); j = h.index('};', i)
names = {}; n = 0
for m in re.finditer(r'GGML_OP_([A-Z0-9_]+)\s*(?:=\s*(\d+))?,', h[i:j]):
    n = int(m.group(2)) if m.group(2) else n + 1
    names[n] = m.group(1)
log, comp, a, b = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
rows = []
pat = re.compile(r'^NODEPROF compute=%s op=(\S+) grp=(\d+) ne=(\S+) ty=(-?\d+) s0op=(-?\d+) s0ty=(-?\d+) bytes=(\d+) exec_us=([0-9.]+) name=(.*)$' % comp)
for l in open(log, errors='replace'):
    if l.startswith('NODEPROF compute=%s ' % comp):
        m = pat.match(l.rstrip('\n'))
        rows.append((m.group(1), int(m.group(2)), m.group(3), names.get(int(m.group(6)), '?'), float(m.group(8)), m.group(9)))
ia = [k for k, r in enumerate(rows) if re.search(r'-%s\b' % a, r[5])]
ib = [k for k, r in enumerate(rows) if re.search(r'-%s\b' % b, r[5])]
print(len(rows), 'groups; first *-%s at %s, first *-%s at %s' % (a, ia[:3], b, ib[:3]))
s, e = ia[0], ib[0]
tot = 0.0
for k in range(s, e):
    r = rows[k]
    tot += r[4]
    if r[0] in ('VIEW', 'RESHAPE', 'TRANSPOSE', 'PERMUTE'):
        continue
    print('%5d %-14s g%d %-13s s0=%-12s %6.1fus %s' % (k, r[0], r[1], r[2], r[3], r[4], r[5][:70]))
print('groups %d (gpu-dispatch %d), sum %.3f ms' % (e - s, sum(1 for k in range(s, e) if rows[k][0] not in ('VIEW', 'RESHAPE', 'TRANSPOSE', 'PERMUTE')), tot / 1e3))
