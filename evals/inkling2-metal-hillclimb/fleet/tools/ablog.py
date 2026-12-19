"""Read one copied lab job log: strip the '[out] '/'[err] ' prefixes and pull out the result JSON block."""
import json
import re

PREFIX = re.compile(r'^\[(out|err)\] ?')


def lines(path):
    out = []
    with open(path, errors='replace') as f:
        for line in f:
            out.append(PREFIX.sub('', line.rstrip('\n')))
    return out


def result_json(ls):
    """The first top-level '{' ... matching '}' block parsed as JSON; (obj, first_index, last_index) or (None, None, None)."""
    start = None
    for i, s in enumerate(ls):
        if s.strip() == '{':
            start = i
            break
    if start is None:
        return None, None, None
    depth = 0
    for j in range(start, len(ls)):
        s = ls[j].strip()
        depth += s.count('{') - s.count('}')
        if depth == 0:
            try:
                return json.loads('\n'.join(ls[start:j + 1])), start, j
            except ValueError:
                return None, start, j
    return None, start, None


def shape(x, depth=0, maxdepth=2):
    pad = '  ' * depth
    if isinstance(x, dict):
        for k, v in list(x.items())[:60]:
            if isinstance(v, (dict, list)) and depth < maxdepth:
                print('%s%s: %s[%d]' % (pad, k, type(v).__name__, len(v)))
                shape(v, depth + 1, maxdepth)
            else:
                s = json.dumps(v)
                print('%s%s: %s' % (pad, k, s[:100] + ('...' if len(s) > 100 else '')))
    elif isinstance(x, list):
        for v in x[:3]:
            s = json.dumps(v)
            print('%s- %s' % (pad, s[:100] + ('...' if len(s) > 100 else '')))
