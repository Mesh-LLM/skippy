"""Export bounded numeric GPU/API intervals without profiler environment metadata."""

import re
import sqlite3


def summarize(path):
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        names = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        strings = dict(db.execute('SELECT id,value FROM StringIds')) if 'StringIds' in names else {}
        tables = {}
        for name in sorted(names):
            if not re.fullmatch(r"CUPTI_ACTIVITY_KIND_[A-Z_]+", name):
                continue
            columns = [r[1] for r in db.execute(f'PRAGMA table_info("{name}")')]
            if not {'start', 'end'} <= set(columns):
                continue
            selected = [c for c in ('start', 'end', 'globalTid', 'globalPid', 'correlationId',
                                    'streamId', 'deviceId', 'graphId', 'graphNodeId', 'nameId') if c in columns]
            rows = db.execute(f'SELECT {",".join(selected)} FROM "{name}" ORDER BY start LIMIT 250001').fetchall()
            if len(rows) > 250000:
                raise ValueError("timeline numeric export exceeded bounded interval count")
            records = [dict(zip(selected, r)) for r in rows]
            # Only CUDA API names; never export arbitrary StringIds or target/environment tables.
            for row in records:
                if 'nameId' in row:
                    value = strings.get(row['nameId'], '')
                    row['api'] = value if re.fullmatch(r'cu[A-Za-z0-9_]+', value) else 'unresolved'
            tables[name] = records
        if not tables or not any('GRAPH' in n or 'KERNEL' in n for n in tables):
            raise ValueError("timeline has no GPU execution intervals; attribution is NOT RUN")
        return {'scope': 'Observed under graph tracing, not unprofiled performance',
                'tables': tables, 'raw_profiles_uploaded': False,
                'limitations': ['No kernel-family ranking from graph-only tracing',
                                'Intervals may overlap; use interval unions, never summed durations',
                                'Client requests are outside the profiled server process; correlate cautiously']}
