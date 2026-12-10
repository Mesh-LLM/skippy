#!/usr/bin/python3
"""Build a job table (status only; never a spec's env) for job ids read from a JSON list file.

usage: jobs_status.py <ids.json> <out.json>     -> [{id, name, status, machine, created_at, ended_at, rerun_of}]
"""
import json
import subprocess
import sys

PATH = '/opt/homebrew/bin:/usr/local/bin:/Users/jdumay/.local/bin:$HOME/.cargo/bin'
KEYS = ('id', 'name', 'status', 'created_at', 'updated_at', 'rerun_of')


def one(jid):
    p = subprocess.run(['/usr/bin/env', 'PATH=' + PATH, 'jy', 'job', jid], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        return {'id': jid, 'status': 'UNKNOWN', 'error': p.stderr.decode(errors='replace')[:200]}
    d = json.loads(p.stdout.decode())
    r = {'id': d.get('id'), 'name': d.get('name'), 'status': d.get('status'), 'created_at': d.get('created_at'),
         'updated_at': d.get('updated_at'), 'rerun_of': d.get('rerun_of')}
    m = d.get('machine')
    r['machine'] = m.get('name') if isinstance(m, dict) else m
    runs = d.get('runs') or []
    if runs and isinstance(runs[-1], dict):
        r['started_at'] = runs[-1].get('started_at')
        r['ended_at'] = runs[-1].get('ended_at')
    return r


def main():
    ids = json.load(open(sys.argv[1]))
    out = [one(i) for i in ids]
    out.sort(key=lambda x: (x.get('created_at') or '', x['id']))
    json.dump(out, open(sys.argv[2], 'w'), indent=1)
    for r in out:
        print(r['id'], r['status'], r.get('machine'), (r.get('created_at') or '')[:19], (r.get('ended_at') or '-')[:19], (r.get('name') or '')[:80], ('rerun_of=' + str(r['rerun_of'])) if r.get('rerun_of') else '')


if __name__ == '__main__':
    main()
