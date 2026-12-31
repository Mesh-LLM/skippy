# shellcheck shell=bash
# Helpers the kit scripts source: readiness records tied to the committed file, the dense requant's identity,
# llama-bench result parsing and server readiness. Linux (GNU stat).

# size, inode and mtime of a file: a record written for one file does not describe a file renamed over it
file_id() { stat -c '%s %i %Y' "$1" 2>/dev/null; }

# FILE.ok: the pinned sha256 a staged model was checked against, then the id of the file that was checked
marker_write() { # FILE SHA
  local tmp="$1.ok.$$"
  printf '%s %s\n' "$2" "$(file_id "$1")" >"$tmp" && mv -f "$tmp" "$1.ok"
}
marker_valid() { # FILE SHA ("" accepts any sha)
  local sha id
  [[ -f "$1" && -f "$1.ok" ]] || return 1
  read -r sha id <"$1.ok" || return 1
  [[ -z "$2" || "$sha" == "$2" ]] && [[ -n "$id" && "$id" == "$(file_id "$1")" ]]
}

# FILE.conv: the settings a converted file was made with (one line), then its id. Written only after the
# converter succeeded and its output was renamed into place, so a partial output never has one.
conv_write() { # FILE RECORD
  local tmp="$1.conv.$$"
  printf '%s\n%s\n' "$2" "$(file_id "$1")" >"$tmp" && mv -f "$tmp" "$1.conv"
}
conv_valid() { # FILE RECORD ("" accepts any settings)
  local rec id
  [[ -s "$1" && -f "$1.conv" ]] || return 1
  { read -r rec && read -r id; } <"$1.conv" || return 1
  [[ -z "$2" || "$rec" == "$2" ]] && [[ "$id" == "$(file_id "$1")" ]]
}

# The dense requant of the target (run_dense_q4.sh makes it, run_ppl.sh reads it). Every setting that decides
# its bytes is in DENSE_RECORD, and the default file name carries a hash of it, so changing DENSE_TYPE,
# DENSE_PATTERN or DENSE_OUTPUT_HEAD makes another file instead of reusing this one. DENSE_SUFFIX names the
# file explicitly; it is reused only when its .conv record matches the current settings.
# shellcheck disable=SC2034 # sets M0, M1, DENSE_RECORD and DENSE_QUANT_ARGS for the caller
dense_target() { # MODELS
  SRC_NAME="Inkling-2-Mini-${INKLING_QUANT:-UD-Q4_K_M}"
  M0="$1/$SRC_NAME.gguf"
  DENSE_TYPE_SEL="${DENSE_TYPE:-q4_K}"
  # the matmul weights of every block that are not experts, routers, conv kernels, clip scales or loop tensors
  DENSE_PATTERN_SEL="${DENSE_PATTERN:-^blk\.[0-9]+\.(attn_(gate|k|output|post_conv|q|rel|sink_proj|v|k_conv_proj|v_conv_proj)|ffn_(gate|down|up))\.weight$}"
  DENSE_QUANT_ARGS=(--tensor-type "$DENSE_PATTERN_SEL=$DENSE_TYPE_SEL")
  [[ "${DENSE_OUTPUT_HEAD:-1}" == 1 ]] && DENSE_QUANT_ARGS+=(--tensor-type "^output\.weight$=$DENSE_TYPE_SEL")
  DENSE_RECORD="source=$SRC_NAME.gguf ftype=q4_K_M keep-untouched=1 output_head=${DENSE_OUTPUT_HEAD:-1} type=$DENSE_TYPE_SEL pattern=$DENSE_PATTERN_SEL"
  local id
  id=$(printf '%s' "$DENSE_RECORD" | sha256sum | cut -c1-10)
  M1="$1/$SRC_NAME${DENSE_SUFFIX:--dense$DENSE_TYPE_SEL-$id}.gguf"
}

# avg_ts of the last llama-bench CSV row on stdin; fails when the run printed no result row (llama-bench writes
# the header before it loads the model, so a failed run still prints one line)
bench_ts() {
  python3 -c '
import csv, sys
rows = list(csv.DictReader(sys.stdin))
try:
    print(float(rows[-1]["avg_ts"]))
except (IndexError, KeyError, ValueError):
    sys.exit(1)'
}

# Poll URL until it answers. Fails as soon as PID exits, or after TRIES seconds.
wait_ready() { # PID URL [TRIES]
  local _
  for _ in $(seq 1 "${3:-1800}"); do
    curl -sf -m 5 "$2" >/dev/null 2>&1 && return 0
    kill -0 "$1" 2>/dev/null || return 1
    sleep 1
  done
  return 1
}

# export a space-separated list of NAME=VALUE settings, one variable each
export_settings() { # "A=1 B=2"
  local -a kv
  read -r -a kv <<<"$1"
  [[ ${#kv[@]} -eq 0 ]] || export "${kv[@]}"
}
