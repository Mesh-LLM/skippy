#!/usr/bin/python3
"""record_entry.py - add one dated section to Part B of record/FLEET.md (dry run by default).

usage: record_entry.py <markdown file> [--write]
The text may contain <NOW>; it is replaced by the write time, and the file's write time must equal it.
Refuses a text whose first line already exists in the record (no entry twice). The ledger is not touched.
"""
import os
import sys
import time

FLEET = '/Users/jdumay/skippy-fleet-hillclimb/record/FLEET.md'
MARK = '\n---\n\n# Part A: recovered text'


def main():
    write = '--write' in sys.argv
    text = open(sys.argv[1]).read().strip('\n')
    src = open(FLEET).read()
    assert src.count(MARK) == 1, 'Part A marker'
    head, tail = src.split(MARK)
    first = text.split('\n')[0]
    assert first.split('(written')[0].strip() not in head, 'this entry is already in the record'
    mt = None
    for attempt in range(6):
        now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        new = head.rstrip('\n') + '\n\n' + text.replace('<NOW>', now) + '\n' + MARK + tail
        if not write:
            print(new[:1500])
            print('... (%d lines added)' % (text.count('\n') + 1))
            return
        open(FLEET, 'w').write(new)
        assert open(FLEET).read() == new, 'read-back'
        mt = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(os.stat(FLEET).st_mtime))
        if mt == now:
            break
    assert mt == now, ('the record timestamp must equal the real write time', now, mt)
    print('recorded at %s: %s' % (now, first))


if __name__ == '__main__':
    main()
