#!/usr/bin/env bash
# Offline contract tests: no GitHub calls or native hardware required.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
fixture=$(mktemp -d)
trap 'rm -rf -- "$fixture"' EXIT
export FIXTURE=$fixture
export SOURCE_SHA=1111111111111111111111111111111111111111
export GITHUB_RUN_ID=42 GITHUB_RUN_ATTEMPT=2 GITHUB_EVENT_NAME=pull_request_target
export PLAN=success REQUIRED=true RESULT=success
export GITHUB_EVENT_PATH="$fixture/event.json" GITHUB_STEP_SUMMARY="$fixture/summary.md"
mkdir -p "$fixture/bin"
export PATH="$fixture/bin:$PATH"
cat > "$fixture/bin/gh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
if [[ $1 == run && $2 == download ]]; then
  [[ $3 != 40 || ! -f $FIXTURE/download-fails ]] || exit 1
  [[ $4 == --repo && $5 == Mesh-LLM/skippy && $6 == --pattern && $8 == --dir ]] || exit 1
  # Like gh, a pattern download puts each artifact in a directory of its name.
  case $3:$7 in
    '40:inference-*-40-*') source=$FIXTURE/baseline ;;
    '42:inference-*-42-*') source=$FIXTURE/attempts ;;
    '50:inference-*-50-*') source=$FIXTURE/partial-baseline ;;
    '51:inference-*-51-*') source=$FIXTURE/push-baseline ;;
    *) exit 1 ;;
  esac
  [[ -n $(ls -A "$source" 2>/dev/null) ]] || { echo 'no valid artifacts found to download' >&2; exit 1; }
  mkdir -p "$9"
  cp -R "$source/." "$9/"
  exit
fi
[[ $1 == api ]]
has_paginate=false
has_slurp=false
for arg in "$@"; do
  [[ $arg == --paginate ]] && has_paginate=true
  [[ $arg == --slurp ]] && has_slurp=true
done
if [[ $has_slurp == true && $has_paginate != true ]]; then
  echo '`--paginate` required when passing `--slurp`' >&2
  exit 1
fi
if [[ $2 == */workflows/inference.yml/runs\?* && $has_paginate == true ]]; then
  echo 'runs query must fetch a single page without --paginate' >&2
  exit 1
fi
if [[ ${3:-} == --method ]]; then
  printf '%s %s\n' "$2" "$4" > "$FIXTURE/mutation"
  cp "$6" "$FIXTURE/posted.json"
else
  case $2 in
    */workflows/inference.yml/runs\?*) cat "$FIXTURE/main-runs.json" ;;
    */git/trees/1111111111111111111111111111111111111111\?*) [[ ! -f $FIXTURE/tree-fails ]] && cat "$FIXTURE/current-tree.json" || exit 1 ;;
    */git/trees/2222222222222222222222222222222222222222\?*) [[ ! -f $FIXTURE/tree-fails ]] && cat "$FIXTURE/main-tree.json" || exit 1 ;;
    */runs/40/jobs\?filter=all\&per_page=100) cat "$FIXTURE/main-jobs.json" ;;
    */runs/42/jobs\?filter=all\&per_page=100) cat "$FIXTURE/jobs.json" ;;
    */runs/50/jobs\?filter=all\&per_page=100) [[ -f $FIXTURE/partial-jobs.json ]] && cat "$FIXTURE/partial-jobs.json" || exit 1 ;;
    */runs/51/jobs\?filter=all\&per_page=100) [[ -f $FIXTURE/push-jobs.json ]] && cat "$FIXTURE/push-jobs.json" || exit 1 ;;
    */comments\?*) cat "$FIXTURE/comments.json" ;;
    */pulls/52) cat "$FIXTURE/pr.json" ;;
    *) exit 1 ;;
  esac
fi
EOF
chmod +x "$fixture/bin/gh"
printf '{"number":52}\n' > "$GITHUB_EVENT_PATH"
jq -n --arg sha "$SOURCE_SHA" '{state:"open",head:{sha:$sha}}' > "$fixture/pr.json"
printf '[[]]\n' > "$fixture/comments.json"
jq '[.models[] | select(.pr) | (.id + "-standalone"), (select(.split) | .id + "-split")]' \
  "$root/ci/inference-ladder.json" > "$fixture/rows.json"
jq 'to_entries | map({id:(.key+1), name:("qualification ("+.value+")"), conclusion:"success",
    run_attempt:2, started_at:"2026-12-22T22:23:16Z", completed_at:"2026-12-22T22:37:31Z"}) |
  [{jobs: .[:3]}, {jobs: .[3:]}]' \
  "$fixture/rows.json" > "$fixture/jobs.json"
row=$(jq -r '.[0]' "$fixture/rows.json")
current="$fixture/attempts/inference-$row-42-2"
mkdir -p "$current"
receipt="$current/$row-job.json"
rates="$current/$row-throughput.json"
jq -n --arg sha "$SOURCE_SHA" '{repo_rev:$sha,id:"job_test",status:"succeeded",runs:[{id:"run_test",status:"succeeded"}]}' > "$receipt"
jq -n --arg sha "$SOURCE_SHA" --arg row "$row" '{source_sha:$sha,configuration:$row,job_id:"job_test",run_id:"run_test",workload:"DGX Spark warm probe v2",requests:3,prefill_tokens:300,prefill_ms:600,decode_tokens:384,decode_ms:3840}' > "$rates"
cp "$rates" "$fixture/good-rates.json"
cp "$receipt" "$fixture/good-receipt.json"

report() {
  rm -rf "$fixture/evidence"
  rm -f "$fixture/posted.json" "$fixture/mutation" "$GITHUB_STEP_SUMMARY"
  bash "$root/scripts/inference-report.sh" "$fixture/evidence" > "$fixture/stdout" 2> "$fixture/stderr"
}
reject() {
  if report; then printf 'Expected rejection: %s\n' "$*" >&2; exit 1; fi
  [[ ! -f $fixture/posted.json ]]
}

report
jq -e '.body | contains("Lab Qualification: Passed") and contains("| 500.0 | Unavailable | 100.0 | Unavailable |") and contains("/job/1") and (contains("pilot.jianyang.cloud") | not) and (contains("Lab record") | not) and contains("/attempts/2")' "$fixture/posted.json" > /dev/null
grep -q 'POST$' "$fixture/mutation"
cmp "$GITHUB_STEP_SUMMARY" <(jq -rj .body "$fixture/posted.json")

# Old protected producers remain readable, but their short answers are never warm TPS.
jq 'del(.workload) | .decode_tokens=11 | .decode_ms=400' "$fixture/good-rates.json" > "$rates"
report
jq -e '.body | contains("Lab Qualification: Passed") and contains("| Unavailable | Unavailable | Unavailable | Unavailable |")' "$fixture/posted.json" > /dev/null
cp "$fixture/good-rates.json" "$rates"
jq '.decode_tokens=11' "$fixture/good-rates.json" > "$rates"
reject 'short answers mislabeled as warm probes'
cp "$fixture/good-rates.json" "$rates"

# Paginated comments: ignore forged markers and preserve newer generations.
jq -n '[[],[
  {id:7,user:{login:"github-actions[bot]",type:"Bot"},body:"<!-- skippy-inference-results:v1 -->\n<!-- run:42:1 -->\nold"},
  {id:8,user:{login:"person",type:"User"},body:"<!-- skippy-inference-results:v1 -->\n<!-- run:99:9 -->\nforged"}
]]' > "$fixture/comments.json"
report
grep -q '/issues/comments/7 PATCH$' "$fixture/mutation"
for generation in '43:1' '42:3'; do
  jq --arg generation "$generation" '.[1][0].body = ("<!-- skippy-inference-results:v1 -->\n<!-- run:" + $generation + " -->")' "$fixture/comments.json" > "$fixture/newer.json"
  cp "$fixture/comments.json" "$fixture/old.json"
  cp "$fixture/newer.json" "$fixture/comments.json"
  report
  [[ ! -f $fixture/posted.json ]]
  mv "$fixture/old.json" "$fixture/comments.json"
done
for changed in '.state="closed"' '.head.sha="2222222222222222222222222222222222222222"'; do
  cp "$fixture/pr.json" "$fixture/open.json"
  jq "$changed" "$fixture/open.json" > "$fixture/pr.json"
  report
  [[ ! -f $fixture/posted.json ]]
  mv "$fixture/open.json" "$fixture/pr.json"
done

for field in source_sha configuration job_id run_id requests; do
  jq --arg field "$field" '.[$field]="wrong"' "$fixture/good-rates.json" > "$rates"
  reject "$field mismatch"
done
cp "$fixture/good-rates.json" "$rates"
for changed in '.repo_rev="wrong"' '.id="job_bad)[url]"' '.status="failed"' '.runs[-1].id="run_wrong"' '.runs[-1].status="failed"'; do
  jq "$changed" "$fixture/good-receipt.json" > "$receipt"
  reject "$changed"
done
cp "$fixture/good-receipt.json" "$receipt"
for value in 0 -1; do
  jq --argjson value "$value" '.prefill_ms=$value' "$fixture/good-rates.json" > "$rates"
  report
  jq -e '.body | contains("| Unavailable | Unavailable | 100.0 | Unavailable |")' "$fixture/posted.json" > /dev/null
done
cp "$fixture/good-rates.json" "$rates"
for state in failure cancelled skipped timed_out startup_failure ''; do
  jq --arg state "$state" '.[0].jobs[0].conclusion=$state' "$fixture/jobs.json" > "$fixture/failed.json"
  cp "$fixture/jobs.json" "$fixture/success.json"
  mv "$fixture/failed.json" "$fixture/jobs.json"
  report
  jq -e '.body | contains("Lab Qualification: Failed or incomplete") and (contains("| 500.0 | Unavailable | 100.0 | Unavailable |") | not)' "$fixture/posted.json" > /dev/null
  mv "$fixture/success.json" "$fixture/jobs.json"
done
mv "$fixture/jobs.json" "$fixture/all-jobs.json"
printf '[{"jobs":[]}]\n' > "$fixture/jobs.json"
report
jq -e '.body | contains("Lab Qualification: Failed or incomplete") and contains("Missing or incomplete")' "$fixture/posted.json" > /dev/null
REQUIRED=false reject 'irrelevant change'
GITHUB_EVENT_NAME=pull_request reject 'unprotected event'
SOURCE_SHA=invalid reject 'mutable source'
# Latest successful main: ignore newer failed runs and PR branches called main.
cp "$fixture/good-receipt.json" "$receipt"
cp "$fixture/good-rates.json" "$rates"
jq '[{jobs: [.[] | .jobs[]]}]' "$fixture/all-jobs.json" > "$fixture/jobs.json"
export BASELINE_SHA=2222222222222222222222222222222222222222
jq -n --arg sha "$BASELINE_SHA" '{workflow_runs:[
  {id:40,run_attempt:3,head_branch:"main",head_sha:$sha,conclusion:"success",event:"workflow_dispatch",created_at:"2026-11-21"},
  {id:30,run_attempt:1,head_branch:"main",head_sha:$sha,conclusion:"success",event:"schedule",created_at:"2026-11-20"},
  {id:50,run_attempt:1,head_branch:"main",head_sha:$sha,conclusion:"failure",event:"schedule",created_at:"2026-11-22"},
  {id:60,run_attempt:1,head_branch:"main",head_sha:$sha,conclusion:"success",event:"pull_request_target",created_at:"2026-11-22"}
]}' > "$fixture/main-runs.json"
jq '.[0].jobs[].run_attempt=3' "$fixture/jobs.json" > "$fixture/main-success.json"
cp "$fixture/main-success.json" "$fixture/main-jobs.json"
jq -n '{truncated:false,tree:(["scripts/inference-execute.py", "scripts/lib/inference_checks.py",
  "scripts/lib/inference_throughput.py", "scripts/lib/inference_probe.py",
  "scripts/lib/inference_pr_trace.py", "scripts/lib/inference_inputs.py",
  "scripts/lib/inference_ladder.py", "scripts/lib/ci_artifacts.py", "scripts/lib/ci_process.py",
  "scripts/lib/ci_smoke.py", "scripts/inference-build.py", "ci/inference.just",
  "ci/inference-ladder.json", "ci/inference-quality.json", "ci/inference-artifacts.json",
  "ci/inference-pr-trace.jsonl", ".gi/templates.yaml"] | map({path:.,type:"blob",sha:"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}))}' > "$fixture/current-tree.json"
cp "$fixture/current-tree.json" "$fixture/main-tree.json"
baseline="$fixture/baseline/inference-$row-40-3"
mkdir -p "$baseline"
jq -n --arg sha "$BASELINE_SHA" --arg row "$row" '{schema_version:1,source_sha:$sha,profile:"pr",hardware:"nvidia-gb10-dgx-spark",rows:[{id:$row,mode:"standalone",machines:1}]}' > "$baseline/plan.json"
jq '.machine.host={arch:"aarch64",chip:"Cortex-X925",cpu_cores:20,gpu:"NVIDIA GB10",gpu_count:1}' "$receipt" > "$fixture/hardware-job.json"
cp "$fixture/hardware-job.json" "$receipt"
jq --arg sha "$BASELINE_SHA" '.repo_rev=$sha' "$receipt" > "$baseline/$row-job.json"
jq --arg sha "$BASELINE_SHA" '.source_sha=$sha | .prefill_ms=1200 | .decode_ms=1920' "$rates" > "$baseline/$row-throughput.json"
report
grep -q 'Skipping main baseline candidate run 50 (attempt 1): could not read jobs' "$fixture/stderr"
jq -e '.body | contains("| 500.0 | +100.0% (main 250.0) | 100.0 | -50.0% (main 200.0) ⚠️ |") and contains("Advisory performance check:") and contains("Coarse PR trace sanity") and contains("| `qwen35-4b-standalone` | Unavailable | Unavailable | Unavailable | Unavailable | Unavailable | Unavailable |") and contains("/runs/40/attempts/3") and contains("commit `2222222222222222222222222222222222222222` (2026-11-21).")' "$fixture/posted.json" > /dev/null
# A main re-run inherits legs that passed earlier: their evidence keeps attempt 1.
inherited="$fixture/baseline/inference-$row-40-1"
mv "$baseline" "$inherited"
# A new execution cannot reuse a deleted sample from an older attempt.
report
jq -e '.body | contains("| 500.0 | Unavailable | 100.0 | Unavailable |")' "$fixture/posted.json" > /dev/null
jq '.[0].jobs[0] as $job | . + [{jobs:[($job | .id=90 | .run_attempt=1)]}]' \
  "$fixture/main-success.json" > "$fixture/main-jobs.json"
report
jq -e '.body | contains("+100.0% (main 250.0)")' "$fixture/posted.json" > /dev/null
mv "$inherited" "$baseline"
cp "$fixture/main-success.json" "$fixture/main-jobs.json"
cp "$baseline/$row-throughput.json" "$fixture/main-rates.json"
cp "$baseline/plan.json" "$fixture/main-plan.json"
cp "$baseline/$row-job.json" "$fixture/main-job.json"

# Same run data emitted by #118: select nightly smoke, never extended AgentX.
nightly="$fixture/baseline/inference-smoke-$row-40-3"
mv "$baseline" "$nightly"
jq --arg row "$row" '.[0].jobs[0].name=("qualification (smoke-"+$row+")")' "$fixture/main-success.json" > "$fixture/main-jobs.json"
report
jq -e '.body | contains("+100.0% (main 250.0)")' "$fixture/posted.json" > /dev/null
# Both aliases can name a sample. Only a unique latest execution is usable.
cp -R "$nightly" "$inherited"
jq '.prefill_ms=800' "$fixture/main-rates.json" > "$inherited/$row-throughput.json"
jq --arg row "$row" '.[0].jobs[0] as $job | .[0].jobs += [($job | .id=90 | .run_attempt=1),
  ($job | .id=91 | .name="qualification (smoke-"+$row+")")]' \
  "$fixture/main-success.json" > "$fixture/main-jobs.json"
report
jq -e '.body | contains("+100.0% (main 250.0)")' "$fixture/posted.json" > /dev/null
mv "$inherited" "$baseline"
jq '.[0].jobs |= map(select(.run_attempt == 3))' "$fixture/main-jobs.json" > "$fixture/aliases.json"
mv "$fixture/aliases.json" "$fixture/main-jobs.json"
report
jq -e '.body | contains("| 500.0 | Unavailable | 100.0 | Unavailable |")' "$fixture/posted.json" > /dev/null
rm -rf "$baseline"
mv "$nightly" "$baseline"
cp "$fixture/main-success.json" "$fixture/main-jobs.json"

unavailable() {
  report
  jq -e '.body | contains("| 500.0 | Unavailable | 100.0 | Unavailable |")' "$fixture/posted.json" > /dev/null
}
for changed in '.profile="nightly"' '.source_sha="wrong"' '.rows[0].mode="split"'; do
  jq "$changed" "$fixture/main-plan.json" > "$baseline/plan.json"
  unavailable
done
cp "$fixture/main-plan.json" "$baseline/plan.json"
for changed in '.source_sha="wrong"' '.run_id="run_wrong"' '.prefill_ms=0 | .decode_ms=0' '.prefill_tokens=301 | .decode_tokens=31' 'del(.workload)'; do
  jq "$changed" "$fixture/main-rates.json" > "$baseline/$row-throughput.json"
  unavailable
done
cp "$fixture/main-rates.json" "$baseline/$row-throughput.json"
for changed in '.machine.host.gpu="other"' '.machine.host=null' '.status="failed"'; do
  jq "$changed" "$fixture/main-job.json" > "$baseline/$row-job.json"
  unavailable
done
cp "$fixture/main-job.json" "$baseline/$row-job.json"
jq '.[0].jobs[0].conclusion="failure"' "$fixture/main-success.json" > "$fixture/main-jobs.json"
unavailable
cp "$fixture/main-success.json" "$fixture/main-jobs.json"
# One phase can remain comparable when only the other phase has different work.
jq '.prefill_tokens=301' "$fixture/main-rates.json" > "$baseline/$row-throughput.json"
report
jq -e '.body | contains("| 500.0 | Unavailable | 100.0 | -50.0% (main 200.0) ⚠️ |")' "$fixture/posted.json" > /dev/null
# Within +-10% emits no advisory warning banner or marker.
jq '.decode_ms=(384000 / 95.0)' "$fixture/good-rates.json" > "$rates"
jq '.prefill_ms=600 | .decode_ms=3840' "$fixture/main-rates.json" > "$baseline/$row-throughput.json"
report
jq -e '.body | contains("95.0 | -5.0% (main 100.0) |") and (contains("-5.0% (main 100.0) ⚠️") | not) and (contains("Advisory performance check:") | not)' "$fixture/posted.json" > /dev/null
cp "$fixture/good-rates.json" "$rates"
# PR Mooncake micro-trace: baseline deltas, >10% warning, and fail-closed invalidation.
pr_trace_file="$current/$row-pr-trace.json"
trace_sha=$(shasum -a 256 "$root/ci/inference-pr-trace.jsonl" | awk '{print $1}')
jq -n --arg sha "$SOURCE_SHA" --arg row "$row" --arg tsha "$trace_sha" '{schema_version:1,workload:"DGX Spark PR trace v1",source_sha:$sha,configuration:$row,trace_sha256:$tsha,concurrency:4,requests:20,output_tok_s:160.0,ttft_ms_p50:55.0,itl_ms_p50:20.0,request_per_s:1.2,job_id:"job_test",run_id:"run_test"}' > "$pr_trace_file"
cp "$pr_trace_file" "$fixture/good-pr-trace.json"
jq -n --arg sha "$BASELINE_SHA" --arg row "$row" --arg tsha "$trace_sha" '{schema_version:1,workload:"DGX Spark PR trace v1",source_sha:$sha,configuration:$row,trace_sha256:$tsha,concurrency:4,requests:20,output_tok_s:200.0,ttft_ms_p50:50.0,itl_ms_p50:20.0,request_per_s:1.5,job_id:"job_test",run_id:"run_test"}' > "$baseline/$row-pr-trace.json"
jq '.prefill_ms=600 | .decode_ms=3840' "$fixture/main-rates.json" > "$baseline/$row-throughput.json"
report
jq -e '.body | contains("| `qwen35-4b-standalone` | 160.0 | -20.0% (main 200.0) ⚠️ | 55.0 | +10.0% (main 50.0) | 20.0 | +0.0% (main 20.0) |") and contains("Advisory performance check:")' "$fixture/posted.json" > /dev/null
jq '.source_sha="wrong"' "$fixture/good-pr-trace.json" > "$pr_trace_file"
reject 'PR trace source_sha mismatch'
rm -f "$pr_trace_file" "$baseline/$row-pr-trace.json"
cp "$fixture/main-rates.json" "$baseline/$row-throughput.json"
# Use unrounded values: both decode rates display 100.0 but the delta is +0.1%.
jq '.decode_ms=(384000 / 100.04)' "$fixture/good-rates.json" > "$rates"
jq '.prefill_ms=600 | .decode_ms=(384000 / 99.98)' "$fixture/main-rates.json" > "$baseline/$row-throughput.json"
report
jq -e '.body | contains("+0.0% (main 500.0)") and contains("100.0 | +0.1% (main 100.0)")' "$fixture/posted.json" > /dev/null
cp "$fixture/good-rates.json" "$rates"
cp "$fixture/main-rates.json" "$baseline/$row-throughput.json"
all_missing=$(jq -r '[.tree[].path] | sort | join(", ")' "$fixture/current-tree.json")
for pair in \
  '.truncated=true|tree truncated' \
  '.tree[0].sha="changed"|changed: scripts/inference-execute.py' \
  '.tree |= map(if .path == "ci/inference-ladder.json" then .sha = "changed" else . end)|changed: ci/inference-ladder.json' \
  ".tree=[]|missing: $all_missing"; do
  changed=${pair%|*}
  expected_detail=${pair##*|}
  jq "$changed" "$fixture/current-tree.json" > "$fixture/main-tree.json"
  unavailable
  jq -e --arg detail "$expected_detail" '.body | contains("workload inputs changed or could not be verified") and contains($detail)' "$fixture/posted.json" > /dev/null
done
cp "$fixture/current-tree.json" "$fixture/main-tree.json"
touch "$fixture/tree-fails"
unavailable
jq -e '.body | contains("workload inputs changed or could not be verified (tree lookup failed)")' "$fixture/posted.json" > /dev/null
rm "$fixture/tree-fails"

# A failed scheduled nightly whose PR smoke legs all passed still provides the baseline,
# even when the PR row's nightly-profile twin failed and uploaded a non-PR artifact.
partial_dir="$fixture/partial-baseline/inference-smoke-$row-50-1"
nightly_twin_dir="$fixture/partial-baseline/inference-$row-50-1"
mkdir -p "$partial_dir" "$nightly_twin_dir"
cp "$fixture/main-plan.json" "$partial_dir/plan.json"
cp "$fixture/main-job.json" "$partial_dir/$row-job.json"
jq '.prefill_ms=1200 | .decode_ms=1920' "$fixture/main-rates.json" > "$partial_dir/$row-throughput.json"
jq '.profile="nightly"' "$fixture/main-plan.json" > "$nightly_twin_dir/plan.json"
cp "$fixture/main-job.json" "$nightly_twin_dir/$row-job.json"
jq '.prefill_ms=600 | .decode_ms=3840' "$fixture/main-rates.json" > "$nightly_twin_dir/$row-throughput.json"
jq --arg row "$row" '.[0].jobs |= (map(.run_attempt=1 | .name=("qualification (smoke-" + (.name | ltrimstr("qualification ("))) ) + [{id:99,name:"qualification (qwen38-27b-split)",conclusion:"failure",run_attempt:1,started_at:"2026-11-22T00:00:00Z",completed_at:"2026-11-22T00:10:00Z"}, {id:98,name:("qualification (" + $row + ")"),conclusion:"failure",run_attempt:1,started_at:"2026-11-22T00:00:00Z",completed_at:"2026-11-22T00:10:00Z"}])' \
  "$fixture/main-success.json" > "$fixture/partial-jobs.json"
report
jq -e '.body | contains("Latest complete PR-smoke main:") and contains("/runs/50/attempts/1") and contains("(2026-11-22; non-smoke job failed).") and contains("+100.0% (main 250.0)")' "$fixture/posted.json" > /dev/null
# If a PR smoke leg failed (even when its nightly-profile twin succeeded), fall back to run 40.
jq --arg row "$row" '.[0].jobs |= (map(if .name == ("qualification (smoke-" + $row + ")") then .conclusion = "failure" else . end) + [{id:100,name:("qualification (" + $row + ")"),conclusion:"success",run_attempt:1,started_at:"2026-11-22T00:00:00Z",completed_at:"2026-11-22T00:10:00Z"}])' \
  "$fixture/partial-jobs.json" > "$fixture/partial-smoke-failed.json"
mv "$fixture/partial-smoke-failed.json" "$fixture/partial-jobs.json"
report
jq -e '.body | contains("Latest successful main:") and contains("/runs/40/attempts/3")' "$fixture/posted.json" > /dev/null
# Failed or successful workflow_dispatch nightly runs containing non-PR jobs are skipped.
cp "$fixture/main-runs.json" "$fixture/main-runs-orig.json"
for conclusion in failure success; do
  jq --arg conclusion "$conclusion" '.workflow_runs |= map(if .id == 50 then .event = "workflow_dispatch" | .conclusion = $conclusion else . end)' \
    "$fixture/main-runs-orig.json" > "$fixture/main-runs.json"
  jq --arg conclusion "$conclusion" '.[0].jobs |= (map(.run_attempt=1) + [{id:101,name:"qualification (qwen35-08b-standalone)",conclusion:$conclusion,run_attempt:1,started_at:"2026-11-22T00:00:00Z",completed_at:"2026-11-22T00:10:00Z"}])' \
    "$fixture/main-success.json" > "$fixture/partial-jobs.json"
  report
  jq -e '.body | contains("Latest successful main:") and contains("/runs/40/attempts/3")' "$fixture/posted.json" > /dev/null
done
# A failed push run with a failed leg or a missing PR row falls back to run 40.
jq '.workflow_runs |= map(if .id == 50 then .event = "push" | .conclusion = "failure" else . end)' \
  "$fixture/main-runs-orig.json" > "$fixture/main-runs.json"
for mutate in '.[0].jobs |= (map(.run_attempt=1) | .[0].conclusion = "failure")' '.[0].jobs |= (map(.run_attempt=1) | .[1:])'; do
  jq "$mutate" "$fixture/main-success.json" > "$fixture/partial-jobs.json"
  report
  jq -e '.body | contains("Latest successful main:") and contains("/runs/40/attempts/3")' "$fixture/posted.json" > /dev/null
done
# A successful dispatch with zero qualification jobs or a successful push with a skipped leg falls back to run 40.
jq '.workflow_runs |= map(if .id == 50 then .event = "workflow_dispatch" | .conclusion = "success" else . end)' \
  "$fixture/main-runs-orig.json" > "$fixture/main-runs.json"
printf '[{"jobs":[{"id":102,"name":"plan","conclusion":"success","run_attempt":1,"started_at":"2026-11-22T00:00:00Z","completed_at":"2026-11-22T00:01:00Z"}]}]\n' > "$fixture/partial-jobs.json"
report
jq -e '.body | contains("Latest successful main:") and contains("/runs/40/attempts/3")' "$fixture/posted.json" > /dev/null
jq '.workflow_runs |= map(if .id == 50 then .event = "push" | .conclusion = "success" else . end)' \
  "$fixture/main-runs-orig.json" > "$fixture/main-runs.json"
jq '.[0].jobs |= (map(.run_attempt=1) | .[0].conclusion = "skipped")' \
  "$fixture/main-success.json" > "$fixture/partial-jobs.json"
report
jq -e '.body | contains("Latest successful main:") and contains("/runs/40/attempts/3")' "$fixture/posted.json" > /dev/null
# A failed smoke-<row> leg on workflow_dispatch is never masked by a passing <row> twin.
jq '.workflow_runs |= map(if .id == 50 then .event = "workflow_dispatch" | .conclusion = "failure" else . end)' \
  "$fixture/main-runs-orig.json" > "$fixture/main-runs.json"
jq --arg row "$row" '.[0].jobs |= (map(.run_attempt=1) + [{id:103,name:("qualification (smoke-" + $row + ")"),conclusion:"failure",run_attempt:1,started_at:"2026-11-22T00:00:00Z",completed_at:"2026-11-22T00:10:00Z"}])' \
  "$fixture/main-success.json" > "$fixture/partial-jobs.json"
report
jq -e '.body | contains("Latest successful main:") and contains("/runs/40/attempts/3")' "$fixture/posted.json" > /dev/null
# Attempt-1 success cannot mask an attempt-2 failure, while attempt-2 recovery is accepted.
jq '.workflow_runs |= map(if .id == 50 then .event = "schedule" | .conclusion = "failure" | .run_attempt = 2 else . end)' \
  "$fixture/main-runs-orig.json" > "$fixture/main-runs.json"
jq --arg row "$row" '
  .[0].jobs |= map(.name=("qualification (smoke-" + (.name | ltrimstr("qualification (")))) |
  (.[0].jobs | map(.run_attempt=1)) as $a1 |
  (.[0].jobs | map(.run_attempt=2 | if .name == ("qualification (smoke-" + $row + ")") then .conclusion="failure" | .started_at="2026-11-22T01:00:00Z" | .completed_at="2026-11-22T01:10:00Z" else . end)) as $a2 |
  [{jobs: ($a1 + $a2)}]
' "$fixture/main-success.json" > "$fixture/partial-jobs.json"
report
jq -e '.body | contains("Latest successful main:") and contains("/runs/40/attempts/3")' "$fixture/posted.json" > /dev/null
cp -R "$partial_dir" "$fixture/partial-baseline/inference-smoke-$row-50-2"
jq --arg row "$row" '
  .[0].jobs |= map(.name=("qualification (smoke-" + (.name | ltrimstr("qualification (")))) |
  (.[0].jobs | map(.run_attempt=1 | if .name == ("qualification (smoke-" + $row + ")") then .conclusion="failure" else . end)) as $a1 |
  (.[0].jobs | map(.run_attempt=2 | if .name == ("qualification (smoke-" + $row + ")") then .conclusion="success" | .started_at="2026-11-22T01:00:00Z" | .completed_at="2026-11-22T01:10:00Z" else . end)) as $a2 |
  [{jobs: ($a1 + $a2)}]
' "$fixture/main-success.json" > "$fixture/partial-jobs.json"
report
jq -e '.body | contains("Latest complete PR-smoke main:") and contains("/runs/50/attempts/2") and contains("+100.0% (main 250.0)")' "$fixture/posted.json" > /dev/null
# Cancelled, timed-out, and non-main-branch runs are ignored.
for bad in '.conclusion="cancelled"' '.conclusion="timed_out"' '.head_branch="feature"'; do
  jq --arg sha "$BASELINE_SHA" ".workflow_runs |= map(if .id == 50 then .event = \"push\" | $bad else . end)" \
    "$fixture/main-runs-orig.json" > "$fixture/main-runs.json"
  jq '.[0].jobs |= map(.run_attempt=1)' "$fixture/main-success.json" > "$fixture/partial-jobs.json"
  report
  jq -e '.body | contains("Latest successful main:") and contains("/runs/40/attempts/3")' "$fixture/posted.json" > /dev/null
done
# More than 20 newer eligible failed runs ahead of run 40 hit the 20-candidate cap.
jq --arg sha "$BASELINE_SHA" '.workflow_runs += [range(61; 81) | {id:.,run_attempt:1,head_branch:"main",head_sha:$sha,conclusion:"failure",event:"schedule",created_at:"2026-11-23T00:00:00Z"}]' \
  "$fixture/main-runs-orig.json" > "$fixture/main-runs.json"
rm -f "$fixture/partial-jobs.json"
report
jq -e '.body | contains("no readable main baseline run") and (contains("/runs/40/") | not)' "$fixture/posted.json" > /dev/null
# A successful main push run (from a workload-input change) is selected as the latest baseline.
push_dir="$fixture/push-baseline/inference-$row-51-1"
mkdir -p "$push_dir"
cp "$fixture/main-plan.json" "$push_dir/plan.json"
cp "$fixture/main-job.json" "$push_dir/$row-job.json"
jq '.prefill_ms=1200 | .decode_ms=1920' "$fixture/main-rates.json" > "$push_dir/$row-throughput.json"
jq '.[0].jobs[].run_attempt=1' "$fixture/main-success.json" > "$fixture/push-jobs.json"
jq --arg sha "$BASELINE_SHA" '.workflow_runs += [{id:51,run_attempt:1,head_branch:"main",head_sha:$sha,conclusion:"success",event:"push",created_at:"2026-11-23T01:41:19Z"}]' \
  "$fixture/main-runs-orig.json" > "$fixture/main-runs.json"
report
jq -e '.body | contains("Latest successful main:") and contains("/runs/51/attempts/1") and contains("(2026-11-23).") and contains("+100.0% (main 250.0)")' "$fixture/posted.json" > /dev/null
mv "$fixture/main-runs-orig.json" "$fixture/main-runs.json"
rm -rf "$fixture/partial-baseline" "$fixture/partial-jobs.json" "$fixture/push-baseline" "$fixture/push-jobs.json"
touch "$fixture/download-fails"
unavailable
jq -e '.body | contains("missing, expired or unreadable")' "$fixture/posted.json" > /dev/null
rm "$fixture/download-fails"
rm "$baseline/$row-throughput.json"
unavailable
# A single inherited artifact keeps its name. Inherited jobs get new IDs
# but keep their execution times, even across pages of the jobs response.
prior="$fixture/attempts/inference-$row-42-1"
mv "$current" "$prior"
cp "$fixture/good-pr-trace.json" "$prior/$row-pr-trace.json"
jq '.[0].jobs[0] as $job | . + [{jobs:[($job | .id=90 | .run_attempt=1)]}]' \
  "$fixture/jobs.json" > "$fixture/history.json"
mv "$fixture/history.json" "$fixture/jobs.json"
report
jq -e '.body | contains("| 500.0 |") and contains("| 160.0 |") and contains("/job/1)")' "$fixture/posted.json" > /dev/null
# A rerun of a different leg can publish its new sample alongside the inherited one.
other=$(jq -r '.[1]' "$fixture/rows.json")
rerun="$fixture/attempts/inference-$other-42-2"
mkdir -p "$rerun"
cp "$prior/$row-job.json" "$rerun/$other-job.json"
jq --arg other "$other" '.configuration=$other | .prefill_ms=400' "$fixture/good-rates.json" > "$rerun/$other-throughput.json"
report
jq -e '.body | contains("| 500.0 |") and contains("| 750.0 |")' "$fixture/posted.json" > /dev/null
# A later execution without an artifact cannot borrow either rate or trace.
jq '.[0].jobs[0].started_at="2026-12-23T02:00:00Z" |
  .[0].jobs[0].completed_at="2026-12-23T02:15:00Z"' "$fixture/jobs.json" > "$fixture/fresh.json"
mv "$fixture/fresh.json" "$fixture/jobs.json"
cp -R "$prior" "$fixture/attempts/inference-$row-42-3"
cp -R "$prior" "$fixture/attempts/inference-$row-43-2"
report
jq -e '.body | contains("Lab Qualification: Passed") and (contains("| 500.0 |") or contains("| 160.0 |") | not)' "$fixture/posted.json" > /dev/null
mkdir -p "$current"
cp "$prior/$row-job.json" "$receipt"
jq '.prefill_ms=300' "$fixture/good-rates.json" > "$rates"
report
jq -e '.body | contains("| 1000.0 |") and (contains("| 160.0 |") | not)' "$fixture/posted.json" > /dev/null
rm -rf "$fixture/attempts"
report
grep -q 'No qualification evidence' "$fixture/stderr"
jq -e '.body | contains("Lab Qualification: Passed") and contains("| Passed | Unavailable |")' "$fixture/posted.json" > /dev/null
printf '%s\n' 'Inference report contracts passed'
