#!/usr/bin/python3
"""pass_note.py "<pass log line>" "<note text>" — end of a pass.

Refreshes the 'state read' time of section 5 and appends the pass log line to section 10 of RECOVERY-STATE.md, then
appends the note to BOTH note files (each on its own; never one copy over the other). The times written are the real
write times.
"""
import os
import re
import sys
import time

S = '/Users/jdumay/skippy-fleet-hillclimb/RECOVERY-STATE.md'
NOTES = ('/tmp/fleet-heartbeat-id.txt', '/tmp/m5pro-heartbeat-id.txt')


def stamp(path):
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(os.stat(path).st_mtime))


def main():
    line, note = sys.argv[1], sys.argv[2]
    src = open(S).read()
    assert src.count('## 5. Jobs (state read ') == 1 and src.rstrip('\n').split('\n')[-1].startswith('- 20'), 'unexpected state file layout'
    for attempt in range(6):
        now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        new = re.sub(r'## 5\. Jobs \(state read [^)]*\)', '## 5. Jobs (state read %s)' % now, src, count=1)
        new = new.rstrip('\n') + '\n- %s %s\n' % (now, line)
        open(S, 'w').write(new)
        assert open(S).read() == new, 'read-back'
        if stamp(S) == now:
            break
    assert stamp(S) == now, ('the state file time must equal the real write time', now, stamp(S))
    for p in NOTES:
        open(p, 'a').write('[%s] %s\n \n' % (stamp(S), note))
    print('state file and both note files updated at %s' % stamp(S))


if __name__ == '__main__':
    main()
