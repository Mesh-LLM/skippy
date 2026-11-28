"""Export bounded GPU/graph-launch intervals without profiler environment metadata."""

import re
import sqlite3

MAX_ROWS = 250000


def summarize(path):
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        names = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        strings = dict(db.execute('SELECT id,value FROM StringIds')) if 'StringIds' in names else {}
        tables, inventory, api_counts, omitted = {}, {}, {}, []
        for name in sorted(names):
            if not re.fullmatch(r"CUPTI_ACTIVITY_KIND_[A-Z_]+", name):
                continue
            columns = [r[1] for r in db.execute(f'PRAGMA table_info("{name}")')]
            if not {'start', 'end'} <= set(columns):
                continue
            count = db.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0]
            inventory[name] = {'count': count, 'columns': columns}
            selected = [c for c in ('start', 'end', 'globalTid', 'globalPid', 'correlationId',
                                    'streamId', 'deviceId', 'graphId', 'graphNodeId', 'nameId') if c in columns]
            where = ''
            if name.endswith(('_RUNTIME', '_DRIVER')) and 'nameId' in columns:
                # Millions of sync/query/copy API calls need not become per-row
                # JSON. Preserve complete counts and duration ranges by API;
                # retain individual graph-launch intervals for host/device joins.
                groups = db.execute(f'SELECT nameId,count(*),min(end-start),max(end-start),avg(end-start) '
                                    f'FROM "{name}" GROUP BY nameId LIMIT 4097').fetchall()
                if len(groups) > 4096:
                    raise ValueError(f'{name}: API-name inventory exceeds bound')
                api_counts[name] = [{'api': api_name(strings.get(n, '')), 'count': c,
                                     'min_ns': lo, 'max_ns': hi, 'mean_ns': avg} for n, c, lo, hi, avg in groups]
                ids = [int(n) for n, value in strings.items() if re.match(r'^cu(da)?GraphLaunch', value)]
                where = ' WHERE nameId IN (' + ','.join(map(str, ids)) + ')' if ids else ' WHERE 0'
            rows = db.execute(f'SELECT {",".join(selected)} FROM "{name}"{where} '
                              f'ORDER BY start LIMIT {MAX_ROWS+1}').fetchall()
            if len(rows) > MAX_ROWS:
                omitted.append({'table': name, 'reason': 'interval roster exceeds bound', 'original_count': count})
                continue  # Never present a biased prefix as complete coverage.
            records = [dict(zip(selected, r)) for r in rows]
            for row in records:
                if 'nameId' in row:
                    row['api'] = api_name(strings.get(row['nameId'], ''))
            tables[name] = records
        if not any(('GRAPH' in n or 'KERNEL' in n) and rows for n, rows in tables.items()):
            counts = {n: row['count'] for n, row in inventory.items()}
            raise ValueError(f'timeline has no complete bounded GPU execution intervals; attribution is NOT RUN: {counts}')
        return {'scope': 'Observed under graph tracing, not unprofiled performance',
                'tables': tables, 'inventory': inventory, 'api_counts': api_counts,
                'omitted_interval_tables': omitted, 'raw_profiles_uploaded': False,
                'limitations': ['No kernel-family ranking from graph-only tracing',
                                'Intervals may overlap; use interval unions, never summed durations',
                                'API counts/ranges are complete, individual API rows cover graph launch only',
                                'Any omitted GPU table prevents a complete device-busy attribution',
                                'Client requests are outside the profiled server process; correlate cautiously']}


def api_name(value):
    # Never export arbitrary StringIds or target/environment metadata.
    return value if re.fullmatch(r'cu[A-Za-z0-9_]+', value) else 'unresolved'
