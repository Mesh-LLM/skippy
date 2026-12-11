#!/usr/bin/python3
"""verify_hb.py - verify a heartbeat schedule against its prompt FILE (selected keys only).

usage: verify_hb.py <schedule id> <prompt file> <agent id> [<predecessor id>]
The stored prompt must equal the file except the file's trailing newline (the rendering drops it).
Prints 'VERIFIED' or 'DIFFERENT' and the non-equal opcodes (a correct difflib loop).
"""
import difflib
import hashlib
import json
import os
import sys
import time

sid, fp, agent = sys.argv[1], sys.argv[2], sys.argv[3]
pred = sys.argv[4] if len(sys.argv) > 4 else None
sp = os.path.expanduser('~/.paseo/schedules/%s.json' % sid)
print('now', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), '| schedule file mtime',
      time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(os.stat(sp).st_mtime)))
s = json.load(open(sp))
want = open(fp, encoding='utf-8').read()
got = s.get('prompt') or ''
ok = True
print('id', s.get('id'), '(expected', sid + ')')
print('name', s.get('name'))
print('cadence', json.dumps(s.get('cadence')))
print('status', s.get('status'), '| createdAt', s.get('createdAt'), '| updatedAt', s.get('updatedAt'))
print('nextRunAt', s.get('nextRunAt'), '| expiresAt', s.get('expiresAt'), '| maxRuns', s.get('maxRuns'), '| runs', len(s.get('runs') or []))
print('target', json.dumps(s.get('target')), '(expected agent', agent + ')')
print('file chars', len(want), 'bytes', len(want.encode()), 'sha256', hashlib.sha256(want.encode()).hexdigest())
print('stored chars', len(got), 'sha256', hashlib.sha256(got.encode()).hexdigest())
n = 0
for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, want, got, autojunk=False).get_opcodes():
    if tag != 'equal':
        n += 1
        if n <= 6:
            print('OP', tag, repr(want[i1:i2][:120]), '->', repr(got[j1:j2][:120]))
print('non-equal opcodes', n)
if n != 1 or not (want.endswith('\n') and got == want[:-1]):
    ok = False
if s.get('id') != sid or s.get('status') != 'active' or s.get('maxRuns') != 14 or s.get('runs'):
    ok = False
if (s.get('target') or {}).get('agentId') != agent or (s.get('target') or {}).get('type') != 'agent':
    ok = False
cad = s.get('cadence') or {}
if cad.get('type') != 'cron' or cad.get('expression') != '*/15 * * * *' or cad.get('timezone') != 'UTC':
    ok = False
c = s.get('createdAt') or ''
e = s.get('expiresAt') or ''
try:
    dh = (time.mktime(time.strptime(e[:19], '%Y-%m-%dT%H:%M:%S')) - time.mktime(time.strptime(c[:19], '%Y-%m-%dT%H:%M:%S'))) / 3600.0
    print('expiry after creation (h)', round(dh, 3))
    if abs(dh - 6.0) > 0.01:
        ok = False
except Exception as ex:
    print('expiry arithmetic failed', ex)
    ok = False
if pred:
    pp = os.path.expanduser('~/.paseo/schedules/%s.json' % pred)
    pj = json.load(open(pp))
    print('predecessor', pred, 'runs', len(pj.get('runs') or []), [(r['scheduledFor'][11:16], r['status']) for r in (pj.get('runs') or [])][-3:])
    if len(pj.get('runs') or []) < 8:
        ok = False
print('VERIFIED' if ok else 'DIFFERENT')
sys.exit(0 if ok else 1)
