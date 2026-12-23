#!/usr/bin/env python3
"""Write the `text` column of a parquet file (wikitext raw) to a plain text file: parquet_to_text.py IN OUT."""
import sys

import pyarrow.parquet as pq

table = pq.read_table(sys.argv[1])
with open(sys.argv[2], "w") as out:
    out.write("\n".join(table.column("text").to_pylist()))
