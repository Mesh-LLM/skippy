#!/usr/bin/python3
"""patch_status_pass5_0004.py - bring tools/status_pass5.py up to the picture read at 2026-12-12T00:00Z (asserted replacements only).

usage: patch_status_pass5_0004.py [--write]
Three things changed: (1) c2 is RUNNING - the node sentence names the co-tenants of the node (c2 itself is not one) and the CI co-tenant is flagged;
(2) the lab listing is paginated at 25 rows - the tool refuses a view that is not complete (`jy jobs --status running,queued --limit 100`);
(3) fleet-watch-35 `fb7ca0dd` is the schedule: PREV carries the predecessor id AND the run the schedule was created at (35: the 9th run of 34).
"""
import os
import sys

P = '/Users/jdumay/skippy-fleet-hillclimb/tools/status_pass5.py'
write = '--write' in sys.argv
src = open(P, encoding='utf-8').read()
out = src
n = 0


def rep(a, b):
    global out, n
    assert src.count(a) == 1, ('anchor count in the source', src.count(a), a[:90])
    assert out.count(a) == 1, ('anchor count in the evolving text', out.count(a), a[:90])
    out = out.replace(a, b)
    n += 1


# (3) the schedule: the predecessor id and the run of creation
rep("PREV = {'34': '74365f09'}   # the predecessor schedule id by fleet-watch number (34 was created at the 8th run of 33)",
    "PREV = {'34': ('74365f09', 8), '35': ('6e526006', 9)}   # the predecessor schedule id and the run it was created at, by fleet-watch number")
rep("    old = os.path.expanduser('~/.paseo/schedules/{}.json'.format(PREV[str(num)]))",
    "    pid, prun = PREV[str(num)]\n    old = os.path.expanduser('~/.paseo/schedules/{}.json'.format(pid))")
rep("               'deleted last'.format(num, sch['createdAt'][:19] + 'Z', num - 1, PREV[str(num)],",
    "               'deleted last'.format(num, sch['createdAt'][:19] + 'Z', prun, num - 1, pid,")
rep("    note_hb = ('THIS schedule is fleet-watch-{} (created {} at the 8th run of its predecessor fleet-watch-{} `{}`, {}); ITS successor is fleet-watch-{}, '",
    "    note_hb = ('THIS schedule is fleet-watch-{} (created {} at run {} of its predecessor fleet-watch-{} `{}`, {}); ITS successor is fleet-watch-{}, '")

# (2) the lab view must be complete (the listing is paginated at 25 rows since the lab has more active jobs than that)
rep("js = json.load(open(lv_path)).get('jobs') or []\n",
    "lj = json.load(open(lv_path))\njs = lj.get('jobs') or []\n"
    "assert not lj.get('next_cursor') and len(js) == (lj.get('total') or len(js)), \\\n"
    "    'the lab view is a truncated page (the listing is paginated at 25 rows): read it with --limit 100'\n")
rep("assert R0 not in js, 'the r0 job is in the active list again: this tool is not for that case'",
    "assert R0 not in byid, 'the r0 job is in the active list again: this tool is not for that case'")

# (1) c2 is running: the node sentence names the co-tenants (c2 itself is not one)
rep("node_running = [j for j in on_node if j.get('status') == 'running']\n",
    "node_running = [j for j in on_node if j.get('status') == 'running' and j['id'] != C2]   # c2 itself is not a co-tenant\n"
    "if mine.get('status') == 'running':\n"
    "    assert not [w for w in WAVE if w in byid], 'a job that was queued ahead of c2 is active again while c2 runs - describe it by hand'\n")
rep("if node_running:\n    nr = len(node_running)\n",
    "if mine.get('status') == 'running':\n"
    "    part1 = ('c2 has the node {} to itself in this view'.format(NODE_C2) if not node_running else\n"
    "             'c2 SHARES the node {} with {} other running job{}: {}'.format(\n"
    "                 NODE_C2, len(node_running), '' if len(node_running) == 1 else 's', ', '.join(\n"
    "                     'the {} `{}` (started {}Z{})'.format(\n"
    "                         'CI job' if j.get('kind') == 'ci' else 'job', j['id'], (j.get('started_at') or '')[11:16],\n"
    "                         '' if not j.get('started_at') or not mine.get('started_at') else ', {} seconds {} c2'.format(\n"
    "                             abs(int(t(j['started_at']) - t(mine['started_at']))), 'before' if t(j['started_at']) < t(mine['started_at']) else 'after'))\n"
    "                     for j in node_running)))\n"
    "elif node_running:\n    nr = len(node_running)\n")
rep("if wave_ahead:\n", "if mine.get('status') == 'running':\n"
    "    part2 = 'the node\\'s former holder and every job that was queued ahead of c2 ({}) left the active list'.format(\n"
    "        ', '.join('`{}`'.format(w) for w in WAVE))\n"
    "elif wave_ahead:\n")
rep("if gone:\n", "if gone and mine.get('status') != 'running':\n")
rep("others = ('' if not other_ahead else '; {} other queued job{}",
    "others = ('' if not other_ahead or mine.get('status') == 'running' else '; {} other queued job{}")
rep("if mine.get('status') != 'queued':\n    concl = 'about 40 minutes once started - inferred from c1'\n",
    "if mine.get('status') == 'running':\n"
    "    concl = ('about 40 minutes once started - inferred from c1' + ('; whether a co-tenant disturbs the profile is for the reading tool\\'s validity '\n"
    "              'lines to say when the job ends - INFERRED' if node_running else ''))\n")
rep("byid = {j.get('id'): j for j in js}\n",
    "byid = {j.get('id'): j for j in js}\n"
    "mins_q = (int((t((byid[C2].get('started_at') or '2026-12-11T15:08:10')[:19] + 'Z') - t('2026-12-11T15:08:10Z')) // 60) if C2 in byid else 0)\n")
rep("           'is RUNNING on {} since {} ({} minutes since its queue time; about 40 minutes once started - inferred from c1)'.format(\n"
    "               NODE_C2, (mine.get('started_at') or '')[11:16] + 'Z', mins_c2))\n",
    "           'is RUNNING on {} since {} ({} minutes in the node\\'s queue before that; read-only lab view at {}: {}; {})'.format(\n"
    "               NODE_C2, (mine.get('started_at') or '')[11:16] + 'Z', mins_q, lv_time, sent[:-1].rsplit('; ' + concl, 1)[0], concl))\n")
rep("c2_run_txt = 'RUNNING at {}, {} minutes since its queue time: at the read-only lab view of {} {}; {}'.format(\n"
    "    rhm, mins_c2, lv_time, sent[:-1].rsplit('; ' + concl, 1)[0], concl)\n",
    "c2_run_txt = 'RUNNING at {} (started {}Z, {} minutes in the node\\'s queue): at the read-only lab view of {} {}; {}'.format(\n"
    "    rhm, (mine.get('started_at') or '')[11:16], mins_q, lv_time, sent[:-1].rsplit('; ' + concl, 1)[0], concl)\n")

assert '\t' not in out
compile(out, P, 'exec')
print('replacements', n, '| lines', src.count('\n'), '->', out.count('\n'))
if write:
    bak = '/tmp/dir1/status_pass5.before-0004.py'
    if not os.path.exists(bak):
        open(bak, 'w', encoding='utf-8').write(src)
    open(P, 'w', encoding='utf-8').write(out)
    assert open(P, encoding='utf-8').read() == out
    print('WRITTEN', P)
else:
    print('DRY RUN - nothing written')
