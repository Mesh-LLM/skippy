#!/bin/bash
# Copy the full log of every ENDED job of a job table (from tools/jobs_status.py) into job-logs/.
# usage: save_logs.sh <jobs.json>      one pass, no waiting loop; progress lines go to save-logs.progress
export PATH=/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH
D=/Users/jdumay/skippy-fleet-hillclimb
L=${1:-$D/fleet-jobs-all.json}
P=$D/save-logs.progress
[ -s "$L" ] || { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) no job table $L" >> $P; exit 3; }
for id in $(/usr/bin/python3 -c "
import json, sys
for j in json.load(open(sys.argv[1])):
    if j.get('status') in ('succeeded','failed','cancelled','canceled','error','timeout','done','lost','dead'):
        print(j['id'])
" "$L"); do
  f=$D/job-logs/$id.log
  [ -s "$f" ] && continue
  jy logs "$id" > "$f.part" 2> "$D/job-logs/$id.err"
  rc=$?
  if [ $rc -eq 0 ] && [ -s "$f.part" ]; then
    mv "$f.part" "$f"; echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $id saved $(wc -c < "$f" | tr -d ' ') bytes" >> $P
  else
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $id FAILED rc=$rc" >> $P; rm -f "$f.part"
  fi
done
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) done ($L)" >> $P
