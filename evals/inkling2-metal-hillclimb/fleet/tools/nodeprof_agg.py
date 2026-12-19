#!/usr/bin/python3
"""Read a LOCAL node-level profile (the GGML_METAL_NODE_PROFILE diagnostic of 2026-12-12; never a lab number).

usage: nodeprof_agg.py <server log> [<server log> ...] [--top N] [--all-computes]
Prints, for the decode computes (those whose node count is the modal one among the printed computes):
  per compute: groups, sum of the command buffers' GPU time, the mean time per group;
  then the top groups by summed GPU time, keyed by op + group size + shape + source op + types.
Local timings are used ONLY to choose a hypothesis; tokens/s and lab decisions never come from here.
"""
import re
import sys
from collections import Counter, defaultdict

BEGIN = re.compile(r'^NODEPROF_BEGIN ctx=(\d+) compute=(\d+) nodes=(\d+)$')
LINE = re.compile(r'^NODEPROF compute=(\d+) op=(\S+) grp=(\d+) ne=(\S+) ty=(-?\d+) s0op=(-?\d+) s0ty=(-?\d+) bytes=(\d+) exec_us=([0-9.]+) name=(.*)$')


def read(paths):
    nodes_of = {}
    rows = defaultdict(list)      # (ctx, compute) -> [(key, us, bytes, name)]
    ctx_of = {}
    for p in paths:
        for l in open(p, errors='replace'):
            m = BEGIN.match(l.rstrip('\n'))
            if m:
                nodes_of[(m.group(1), m.group(2))] = int(m.group(3))
                continue
            m = LINE.match(l.rstrip('\n'))
            if m:
                key = (m.group(2), int(m.group(3)), m.group(4), m.group(5), m.group(6), m.group(7))
                ctx = None
                rows[m.group(1)].append((key, float(m.group(9)), int(m.group(8)), m.group(10)))
    return nodes_of, rows


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    top = 40
    if '--top' in sys.argv:
        top = int(sys.argv[sys.argv.index('--top') + 1])
        args = [a for a in args if a != str(top)]
    allc = '--all-computes' in sys.argv
    nodes_of, rows = read(args)
    assert rows, 'no NODEPROF lines'
    # the ctx of each compute: from the BEGIN line is keyed (ctx, compute); map compute -> nodes (any ctx)
    by_nodes = defaultdict(list)
    for (ctx, c), n in nodes_of.items():
        by_nodes[n].append(c)
    dec_nodes = max(by_nodes, key=lambda n: len(by_nodes[n])) if not allc else None
    sel = sorted(by_nodes[dec_nodes], key=int) if dec_nodes else sorted(rows, key=int)
    print('computes printed: %d; node counts: %s' % (len(nodes_of), dict(sorted(Counter(nodes_of.values()).items(), key=lambda t: -t[1])[:6])))
    print('selected computes (nodes=%s): %d' % (dec_nodes, len(sel)))
    per_compute = []
    agg = defaultdict(lambda: [0.0, 0, 0, 0])   # key -> [sum us, count, sum bytes, max us]
    names = defaultdict(Counter)
    for c in sel:
        r = rows[c]
        tot = sum(x[1] for x in r)
        per_compute.append((c, len(r), tot))
        for key, us, b, name in r:
            a = agg[key]
            a[0] += us
            a[1] += 1
            a[2] += b
            a[3] = max(a[3], us)
            names[key][name] += 1
    n = len(sel)
    assert n
    gtot = sum(t for _, _, t in per_compute)
    print('per compute: groups %.1f, gpu time of the command buffers %.1f ms (mean per group %.1f us)' % (
        sum(g for _, g, _ in per_compute) / n, gtot / n / 1e3, gtot / max(1, sum(g for _, g, _ in per_compute))))
    print('per-compute totals (ms): ' + ', '.join('%.1f' % (t / 1e3) for _, _, t in per_compute))
    by_op = defaultdict(lambda: [0.0, 0])
    for key, a in agg.items():
        by_op[key[0]][0] += a[0]
        by_op[key[0]][1] += a[1]
    print('\nBY OP (per compute: ms, groups, us per group):')
    for op, (us, cnt) in sorted(by_op.items(), key=lambda t: -t[1][0]):
        print('  %-28s %8.3f ms %7.1f groups %8.1f us/group' % (op, us / n / 1e3, cnt / n, us / cnt))
    print('\nTOP %d GROUPS (per compute: ms, share of the selected computes\' gpu time, count, mean us, max us, MB):' % top)
    for key, a in sorted(agg.items(), key=lambda t: -t[1][0])[:top]:
        nm = names[key].most_common(1)[0][0]
        print('  %8.3f ms %5.1f pct x%-3d %7.1f us (max %7.1f) %7.2f MB  %-22s grp=%d ne=%s ty=%s s0op=%s s0ty=%s  %s' % (
            a[0] / n / 1e3, 100.0 * a[0] / gtot, a[1] / n, a[0] / a[1], a[3], a[2] / n / 1e6, key[0], key[1], key[2], key[3], key[4], key[5], nm[:48]))


if __name__ == '__main__':
    main()
