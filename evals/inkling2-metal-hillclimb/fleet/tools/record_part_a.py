#!/usr/bin/python3
"""record_part_a.py <markdown file> <marker heading> [--write] [--file <copy of the record>]

Inserts the text immediately before the unique marker line INSIDE Part A of record/FLEET.md (dry run by default).
A registration written before any code or job of a step goes here (a Part A entry); a result or a fact written
after the fact goes to Part B (record_entry.py).

The text may contain <NOW>; it is replaced by the write time, and the file's write time must equal it.
Refuses a text whose first line already exists in the record (no entry twice). Part B is not touched, and the
bytes outside the inserted block are checked to be identical before and after. The ledger is not touched.

--file <path> tries the insertion on another copy of the record instead (a temporary copy); the real record is
not touched in that case.
"""
import os
import sys
import time

FLEET = '/Users/jdumay/skippy-fleet-hillclimb/record/FLEET.md'
MARK = '\n---\n\n# Part A: recovered text'
TRIAL = '20XX-XX-XXTXX:XX:XXZ'


def build(src, text, marker):
    """The record with `text` inserted as one block before the marker line of Part A; asserts everywhere else is identical."""
    assert src.count(MARK) == 1, 'Part A marker'
    head, tail = src.split(MARK)
    first = text.split('\n')[0]
    assert first.split('(registered')[0].strip() not in src, 'this entry is already in the record'
    needle = '\n' + marker + '\n'
    assert tail.count(needle) == 1, 'the marker heading must be one line of Part A, found %d times' % tail.count(needle)
    j = tail.index(needle) + 1                      # start of the marker line
    assert tail[:j].endswith('\n\n'), 'no blank line before the marker'
    new_tail = tail[:j] + text + '\n\n' + tail[j:]
    new = head + MARK + new_tail
    k = new.index(MARK) + len(MARK) + j             # the insertion point in the new text
    assert new[k:k + len(text) + 2] == text + '\n\n', 'block'
    assert new[:k] + new[k + len(text) + 2:] == src, 'the bytes outside the inserted block changed'
    return new


def main():
    args = sys.argv[1:]
    write = '--write' in args
    trial = None
    if '--file' in args:
        i = args.index('--file')
        trial = args[i + 1]
        assert os.path.isfile(trial) and os.path.realpath(trial) != os.path.realpath(FLEET), '--file takes an existing copy of the record'
        del args[i:i + 2]
    pos = [a for a in args if not a.startswith('--')]
    assert len(pos) == 2, __doc__
    text = open(pos[0]).read().strip('\n')
    src = open(trial or FLEET).read()
    first = text.split('\n')[0]
    if trial:
        new = build(src, text.replace('<NOW>', TRIAL), pos[1])
        open(trial, 'w').write(new)
        assert open(trial).read() == new, 'trial read-back'
        print('trial insertion written to the copy: %s' % trial)
        return
    if not write:
        build(src, text.replace('<NOW>', TRIAL), pos[1])
        print('dry run OK: one block before the marker; Part B untouched; nothing written')
        print(text[:1500])
        print('... (%d lines to insert)' % (text.count('\n') + 1))
        return
    mt = None
    for attempt in range(6):
        now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        new = build(src, text.replace('<NOW>', now), pos[1])
        open(FLEET, 'w').write(new)
        assert open(FLEET).read() == new, 'read-back'
        mt = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(os.stat(FLEET).st_mtime))
        if mt == now:
            break
    assert mt == now, ('the record timestamp must equal the real write time', now, mt)
    line = [l for l in new.split('\n') if l.startswith(first.split('(registered')[0].strip())]
    assert len(line) == 1, 'heading'
    print('recorded in Part A at %s: %s' % (now, line[0]))


if __name__ == '__main__':
    main()
