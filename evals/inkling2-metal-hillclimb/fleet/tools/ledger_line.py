#!/usr/bin/python3
"""ledger_line.py <id> <status> <device> <jobs> <context> [--write]

Appends one line to record/ledger-fleet.jsonl (dry run by default):
  {"id": ..., "status": ..., "note_utc": "<real write time>", "device": ..., "jobs": ..., "context": ...}
The ledger must be valid JSON lines before and after; the note time must equal the file's write time.
"""
import json
import os
import sys
import time

D = '/Users/jdumay/skippy-fleet-hillclimb'
P = D + '/record/ledger-fleet.jsonl'


def stamp():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(os.stat(P).st_mtime))


def main():
    args = sys.argv[1:]
    write = '--write' in args
    pos = [a for a in args if not a.startswith('--')]
    assert len(pos) == 5, __doc__
    lid, status, device, jobs, context = pos
    lines = open(P).read().split('\n')
    assert lines[-1] == '', 'the ledger must end with a newline'
    n = 0
    for l in lines[:-1]:
        json.loads(l)
        n += 1
    x = {'id': lid, 'status': status, 'device': device, 'jobs': jobs, 'context': context}
    new = json.dumps(x, sort_keys=True) + '\n'
    if not write:
        print('dry run: %d valid lines; would append: %s' % (n, new[:700]))
        return
    mt = None
    for attempt in range(6):
        now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        x['note_utc'] = now
        new = json.dumps(x, sort_keys=True) + '\n'
        with open(P, 'a') as f:
            f.write(new)
            f.flush()
            os.fsync(f.fileno())
        mt = stamp()
        if mt == now:
            break
        # the second landed in another second: take the line back and write it again
        src = open(P).read()
        assert src.endswith(new)
        open(P, 'w').write(src[:-len(new)])
    assert mt == now, ('the ledger note time must equal the real write time', now, mt)
    got = open(P).read().split('\n')
    assert got[-1] == '' and json.loads(got[-2]) == x, 'read-back'
    print('ledger line %d written at %s: %s %s %s' % (len(got) - 1, now, lid, status, device))


if __name__ == '__main__':
    main()
