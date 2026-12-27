#!/usr/bin/env python3
"""Write the `text` column of a parquet file (wikitext raw) to a plain text file: parquet_to_text.py IN OUT.
OUT appears only once it is complete: the text goes to a temporary file in the same directory first."""
import os
import sys
import tempfile

import pyarrow.parquet as pq

table = pq.read_table(sys.argv[1])
dest = sys.argv[2]
fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(dest)), prefix=".text-")
try:
    with os.fdopen(fd, "w") as out:
        out.write("\n".join(table.column("text").to_pylist()))
    os.replace(tmp, dest)
except BaseException:
    os.unlink(tmp)
    raise
