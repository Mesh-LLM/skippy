#!/usr/bin/python3
"""edit_state_hb33c.py [--write] - section 5's heartbeat bullet: fleet-watch-33 replaces the stale fleet-watch-32 text (dry run by default)."""
import sys
import time
P = '/Users/jdumay/skippy-fleet-hillclimb/RECOVERY-STATE.md'
old = ('- 80 jobs, 79 succeeded, 0 running, 1 queued (c2), 0 UNKNOWN. ONE HEARTBEAT EXISTS: `63e33f28`\n'
       'fleet-watch-32 (item 8; created 2026-12-11T17:17:00Z at the 8th run of fleet-watch-31 `f1ea73c5`, which was\n'
       'deleted at about 17:17Z only after the verification - file confirmed gone 17:17:33Z), kept for c2; first fire 17:30Z, expiring 2026-12-11T23:17:00Z; its\n'
       'prompt file is recovery-src/heartbeat-fleet-watch-32-prompt.txt; this file is authoritative). ROUND 35 IS CLOSED')
new = ('- 81 jobs, 79 succeeded, 1 running (the r0 job), 1 queued (c2), 0 UNKNOWN (read 2026-12-11T19:37:10Z). ONE HEARTBEAT EXISTS: `74365f09`\n'
       'fleet-watch-33 (item 8; created 2026-12-11T19:34:52Z after its predecessor `63e33f28` fleet-watch-32 passed the 8th-run threshold; that one was\n'
       'deleted at about 19:41Z only after the verification - file confirmed gone 19:41:01Z), kept for BOTH jobs; first fire 19:45Z, expiring 2026-12-12T01:35:51Z; its\n'
       'prompt file is recovery-src/heartbeat-fleet-watch-33-prompt.txt; this file is authoritative). ROUND 35 IS CLOSED')
s = open(P, encoding='utf-8').read()
assert s.count(old) == 1, ('anchor', s.count(old))
out = s.replace(old, new)
last = [l for l in out.split('\n') if l.strip()][-1]
assert last.startswith('- 2026-12-11T19:42:49Z ROUND 36 OPENED'), 'pass line last'
print('lines', s.count('\n'), '->', out.count('\n'), '| chars', len(s), '->', len(out))
if '--write' in sys.argv:
    open('/tmp/dir1/STATE.before-hb33c.md', 'w', encoding='utf-8').write(s)
    open(P, 'w', encoding='utf-8').write(out)
    assert open(P, encoding='utf-8').read() == out, 'read-back'
    print('WRITTEN at', time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
