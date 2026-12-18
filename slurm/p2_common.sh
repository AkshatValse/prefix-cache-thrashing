#!/usr/bin/env bash
# The job path of the later stages of the P2 engine test (stages 0, 2, 3a, 3b, 4a, 4b, 5 of FREEZE_A.md Sec. 7). Sourced, not
# executed, by slurm/p2_job_lab.sbatch AFTER slurm/common.sh and the engine file (slurm/engine_sglang.sh), which it uses unchanged
# and whose bytes it never changes (notes/P2_HARNESS_ROUND2_REGISTRATION_2026-11-13.md Sec. 5; critique item (7)). Package D2 of
# the second round of harness work; what a job does step by step, with the line of the freeze behind each step, is in
# notes/P2_HARNESS_ROUND2_GLUE_2026-11-13.md.
#
# "FA" below is results/icml_p2/engine_test/freeze_a/FREEZE_A.md at commit f4b4266 (Freeze A); line numbers are those of that
# file. Nothing here changes a rule of FA.
#
# Inputs (from sbatch --export): REG_LIST (the run list, a file of the form p2_run_list/1), REG_SHA256 (its expected sha256, from
# the submission record, never computed in the job), RUN_IDS (one run id, or the run ids of one job in the order they run,
# separated by blanks or commas; only smokes and closed runs of stage 2 share a job, FA Sec. 7.3 line 1199), and the engine
# variables of the stage 1 jobs. GEN_EXTRA must be unset: the registration check refuses a non-blank value (FA Sec. 2 lines
# 498-501, the job path binds the treatment).
#
# Keep bash-3.2 compatible, as common.sh is (no mapfile, no associative arrays).

P2_CELL_HW="NVIDIA A100-SXM4-80GB, 81920 MiB"            # FA Sec. 2 line 463, exact
P2_MODEL="Qwen/Qwen2.5-7B-Instruct"                       # FA Sec. 2 line 459
P2_MODEL_REVISION="a09a35458c702b33eeacc393d103063234e8bc28"   # FA Sec. 2 line 459

# p2_check_cell_settings: the engine variables of the cell (FA Sec. 2 lines 457-464), read after the engine file has set its
# defaults and before anything else runs. The stage 1 jobs got these values from stage1_submit.sh (lines 231-234); a later job
# that would run the engine with another value is refused before the engine starts. Prints one FATAL line and exits 2.
p2_check_cell_settings() {
  local bad=""
  [ "${MODE:-}" = "p2" ] || bad="$bad MODE='${MODE:-}' (want p2)"
  [ "${ENGINE:-}" = "sglang" ] || bad="$bad ENGINE='${ENGINE:-}' (want sglang, FA line 458)"
  [ "${MODEL:-}" = "$P2_MODEL" ] || bad="$bad MODEL='${MODEL:-}' (want $P2_MODEL, FA line 459)"
  [ "${HF_REVISION:-}" = "$P2_MODEL_REVISION" ] || bad="$bad HF_REVISION='${HF_REVISION:-}' (want $P2_MODEL_REVISION, FA line 459)"
  [ "${POLICY:-}" = "fcfs" ] || bad="$bad POLICY='${POLICY:-}' (want fcfs, FA line 460)"
  [ "${REFRESH:-}" = "1" ] || bad="$bad REFRESH='${REFRESH:-}' (want 1, FA line 460)"
  [ "${LPM_INF:-0}" = "0" ] || bad="$bad LPM_INF='${LPM_INF:-}' (want 0: the stock scheduler, FA line 460)"
  [ "${CONTEXT_LEN:-}" = "49152" ] || bad="$bad CONTEXT_LEN='${CONTEXT_LEN:-}' (want 49152, FA line 460)"
  [ "${ATTN_BACKEND:-flashinfer}" = "flashinfer" ] || bad="$bad ATTN_BACKEND='${ATTN_BACKEND:-}' (want the default, flashinfer, as in stage 1)"
  [ "${KV_TOKENS:-}" = "300000" ] || bad="$bad KV_TOKENS='${KV_TOKENS:-}' (want 300000, FA line 461)"
  [ "${RADIX:-}" = "1" ] || bad="$bad RADIX='${RADIX:-}' (want 1: prefix caching on)"
  [ "${OUTPUT_FEEDBACK:-}" = "server" ] || bad="$bad OUTPUT_FEEDBACK='${OUTPUT_FEEDBACK:-}' (want server, FA line 462)"
  [ "${REQUEST_TOKEN_IDS:-true}" = "true" ] || bad="$bad REQUEST_TOKEN_IDS='${REQUEST_TOKEN_IDS:-}' (want true with server feedback)"
  [ "${CELL_HW_REF:-}" = "$P2_CELL_HW" ] || bad="$bad CELL_HW_REF='${CELL_HW_REF:-}' (want exactly '$P2_CELL_HW', FA line 463)"
  [ "${ALLOW_HW_MISMATCH:-0}" = "0" ] || bad="$bad ALLOW_HW_MISMATCH='${ALLOW_HW_MISMATCH:-}' (want unset or 0: the string is required, FA line 463)"
  [ "${STRICT_FLAGS:-1}" = "1" ] || bad="$bad STRICT_FLAGS='${STRICT_FLAGS:-}' (want unset or 1)"
  [ "${STRICT_FLUSH:-1}" = "1" ] || bad="$bad STRICT_FLUSH='${STRICT_FLUSH:-}' (want unset or 1: every open run starts from a verified empty engine, FA Sec. 7.3 line 1199)"
  # REMAINING_S_OVERRIDE (common.sh line 334, "for tests") would replace the remaining wall time that the time budget reads
  [ -z "${REMAINING_S_OVERRIDE:-}" ] || bad="$bad REMAINING_S_OVERRIDE='${REMAINING_S_OVERRIDE}' (want unset: it bypasses the time budget of FA Sec. 3.3 lines 683-685)"
  if [ -n "$bad" ]; then
    echo "FATAL: the job's settings differ from the cell of FA Sec. 2:$bad" >&2
    exit 2
  fi
}

# p2_slurm_times: the job's TimeLimit, StartTime and EndTime, read once for all runs of the job (registration note Sec. 3 and its
# point 13). squeue first; scontrol when squeue gives no time limit. Outside Slurm, or when neither answers, the three are empty
# and the registration check refuses (it never skips, critique item (9)).
SL_LIMIT=""; SL_START=""; SL_END=""
p2_slurm_times() {
  SL_LIMIT=""; SL_START=""; SL_END=""
  [ -n "${SLURM_JOB_ID:-}" ] || return 0
  if command -v squeue >/dev/null 2>&1; then
    IFS='|' read -r SL_LIMIT SL_START SL_END <<< "$(squeue -h -j "$SLURM_JOB_ID" -o '%l|%S|%e' 2>/dev/null | head -1 | tr -d ' ')"
  fi
  if [ -z "${SL_LIMIT:-}" ] && command -v scontrol >/dev/null 2>&1; then
    local sc
    sc=$(scontrol show job "$SLURM_JOB_ID" -o 2>/dev/null | head -1 | tr ' ' '\n')
    SL_LIMIT=$(sed -n 's/^TimeLimit=//p' <<< "$sc" | head -1)
    SL_START=$(sed -n 's/^StartTime=//p' <<< "$sc" | head -1)
    SL_END=$(sed -n 's/^EndTime=//p' <<< "$sc" | head -1)
  fi
  SL_LIMIT="${SL_LIMIT:-}"; SL_START="${SL_START:-}"; SL_END="${SL_END:-}"
}

# p2_args_file RUN_ID / p2_record_file RUN_ID: where the check of a run writes the generator's arguments and its record.
p2_args_file() { echo "$JOB_DIR/registration_args.$1.txt"; }
p2_record_file() { echo "$JOB_DIR/registration_check.$1.json"; }

# p2_read_args FILE: the generator's arguments that the check printed, one per line, into the array P2_ARGS (no mapfile: bash 3.2).
P2_ARGS=()
p2_read_args() {
  local line
  P2_ARGS=()
  while IFS= read -r line || [ -n "$line" ]; do P2_ARGS+=("$line"); done < "$1"
}

# p2_register_runs: the registration check of EVERY run of the job, before the engine starts (FA Sec. 8 lines 1462-1465; the
# exact command of the registration note Sec. 3, one call per run with the same three times). Any refusal ends the job here, with
# the check's FATAL line and this function's, before launch_engine. Sets P2_RUN_IDS and P2_JOB_NAME.
P2_RUN_IDS=()
P2_JOB_NAME=""
p2_register_runs() {
  require_set REG_LIST; require_set REG_SHA256; require_set RUN_IDS
  [ -f "$REG_LIST" ] || die "REG_LIST $REG_LIST does not exist"
  read -r -a P2_RUN_IDS <<< "$(echo "$RUN_IDS" | tr ',' ' ')"
  [ "${#P2_RUN_IDS[@]}" -ge 1 ] || die "RUN_IDS is empty"
  local rid other n=0
  for rid in "${P2_RUN_IDS[@]}"; do
    n=0; for other in "${P2_RUN_IDS[@]}"; do [ "$other" = "$rid" ] && n=$((n + 1)); done
    [ "$n" -eq 1 ] || die "run id $rid appears $n times in RUN_IDS; a run is run once (this package's reading of FA Sec. 7.3 line 1202, which forbids repeating a run that started)"
  done
  p2_slurm_times
  local head now jn
  head=$(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null) || head=""
  now=$(date -Iseconds)
  log "registration check: list $REG_LIST sha256 $REG_SHA256, runs ${P2_RUN_IDS[*]}, harness checkout ${head:-unknown}, time limit '${SL_LIMIT}' start '${SL_START}' end '${SL_END}' now $now"
  for rid in "${P2_RUN_IDS[@]}"; do
    gen_python -m agentload.registration check \
        --run-list "$REG_LIST" --run-list-sha256 "$REG_SHA256" --run-id "$rid" \
        --env-dir "$JOB_DIR" --git-head "$head" \
        --time-limit "$SL_LIMIT" --start-time "$SL_START" --end-time "$SL_END" --now "$now" \
        --env-path "ENV_GEN=$ENV_GEN" --env-path "ENGINE_ENV=$(engine_env_dir)" --env-path "HF_HOME=${HF_HOME:-}" \
        --repo-dir "$REPO_DIR" --record "$(p2_record_file "$rid")" --gen-extra "${GEN_EXTRA:-}" \
        > "$(p2_args_file "$rid")" || die "registration check refused run $rid (FATAL line above); the engine was not started"
    # every run of the job belongs to one job of the list (only smokes and closed runs of stage 2 share one, FA Sec. 7.3 line 1199)
    jn=$(gen_python -c 'import json, sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["job"]["name"])' \
         "$(p2_record_file "$rid")") || die "cannot read the job name of run $rid from its registration record"
    if [ -z "$P2_JOB_NAME" ]; then P2_JOB_NAME="$jn"
    elif [ "$jn" != "$P2_JOB_NAME" ]; then
      die "run $rid belongs to job '$jn' of the list, run ${P2_RUN_IDS[0]} to job '$P2_JOB_NAME'; one job runs the runs of one listed job only (FA Sec. 7.3 line 1199)"
    fi
    echo "$(date +%T) registration check accepted run_id=$rid job=$jn" >> "$JOB_DIR/job_events.log"
    log "registration check accepted run $rid (listed job $jn); arguments in $(p2_args_file "$rid")"
  done
  log "slurm job name ${SLURM_JOB_NAME:-none}, listed job $P2_JOB_NAME"
}

# p2_time_budget pre|post: the planned runs must fit the time that is left, with the planning allowances of the stage 1 glue
# (330 s per run: GAP_S 180 + RUN_OVERHEAD_S 150; 1,200 s per job: TIME_MARGIN_S 600 + STARTUP_ALLOW_S 600, FA Sec. 3.3 lines
# 683-685). check_time_budget of common.sh plans 0 s for MODE=p2 and skips when the remaining time is unknown; this one counts
# each run's duration_s from the check's arguments and refuses when the remaining time is unknown.
p2_time_budget() {
  local need=0 rid d rem
  for rid in "${P2_RUN_IDS[@]}"; do
    d=$(sed -n 's/^run\.duration_s=//p' "$(p2_args_file "$rid")" | head -1)
    d=$(awk -v x="$d" 'BEGIN { if (x !~ /^[0-9]+(\.[0-9]+)?$/) { print ""; exit } printf "%d", (x == int(x)) ? x : int(x) + 1 }')
    [ -n "$d" ] || die "cannot read run.duration_s of run $rid from $(p2_args_file "$rid")"
    need=$((need + d + GAP_S + RUN_OVERHEAD_S))
  done
  need=$((need + TIME_MARGIN_S))
  [ "$1" = "pre" ] && need=$((need + STARTUP_ALLOW_S))
  rem=$(remaining_seconds)
  [ -n "$rem" ] || die "time budget ($1): the remaining wall time is unknown; the job path never skips this check"
  log "time budget ($1): need ${need}s (runs + ${GAP_S}s gap + ${RUN_OVERHEAD_S}s overhead each, margin ${TIME_MARGIN_S}s$([ "$1" = pre ] && echo ", startup ${STARTUP_ALLOW_S}s")), remaining ${rem}s"
  [ "$need" -le "$rem" ] || die "the listed runs do not fit the remaining wall time ($need s > $rem s): the list's --time for job $P2_JOB_NAME is too short"
}

# p2_probe: the probe of job_main (common.sh lines 689-691), unchanged; a function so that a test can replace it.
p2_probe() {
  log "probe (raw engine response, return_token_ids test, metric names)"
  gen_python -m agentload probe --config configs/agentload_e2_burst.yaml \
      --set "server.base_url=\"$BASE_URL\"" --set "server.model=\"$SERVED_MODEL\"" 2>&1 | tee "$JOB_DIR/probe.txt" || log "probe failed (continuing)"
}

# p2_banner: what the banner of common.sh does not print: the inputs of this job path and the two configurations verbatim.
p2_banner() {
  echo "================ P2 JOB PATH ================"
  echo "REG_LIST=${REG_LIST:-} REG_SHA256=${REG_SHA256:-}"
  echo "RUN_IDS=\"${RUN_IDS:-}\" GEN_EXTRA set: $([ -n "${GEN_EXTRA+x}" ] && echo "yes ('${GEN_EXTRA}')" || echo no)"
  echo "CELL_HW_REF=${CELL_HW_REF:-} HF_REVISION=${HF_REVISION:-} KV_TOKENS=${KV_TOKENS:-} CONTEXT_LEN=${CONTEXT_LEN:-}"
  local f
  for f in "$REPO_DIR"/configs/agentload_p2_open.yaml "$REPO_DIR"/configs/agentload_p2_closed_mix.yaml; do
    [ -f "$f" ] && { echo "##### $f sha256=$(file_sha256 "$f")"; cat "$f"; }
  done
  [ -f "${REG_LIST:-}" ] && echo "##### run list $REG_LIST sha256=$(file_sha256 "$REG_LIST") (expected $REG_SHA256)"
  echo "============================================="
}

# p2_run_all: the runs of the job in the order of RUN_IDS. The first run starts after the start-state flush and canary check of
# p2_job_main; every later run after between_runs (sleep GAP_S, flush, canary), so that every run starts from an empty engine
# verified by the check (FA Sec. 7.3 line 1199). Each run gets the configuration and the --set arguments that its check printed,
# and nothing else of its identity; run_gen adds only the engine's address, model, token-id and feedback settings, the content
# salt, the label, the hardware string and the start-state verdict (common.sh lines 252-273). The run's directory is
# $RESULTS_ROOT/<run id>/<timestamp> (run_gen's --name is the run id) and is written to $JOB_DIR/p2_runs.tsv and the job log.
p2_run_all() {
  local i=0 rid cfg rc nb na rd
  for rid in "${P2_RUN_IDS[@]}"; do
    i=$((i + 1))
    [ "$i" -gt 1 ] && between_runs
    p2_read_args "$(p2_args_file "$rid")"
    [ "${#P2_ARGS[@]}" -ge 2 ] && [ "${P2_ARGS[0]}" = "--config" ] || die "the arguments of run $rid do not begin with --config"
    cfg="${P2_ARGS[1]}"
    nb=$(run_dirs_count)
    echo "$(date +%T) p2 run start run_id=$rid start_verified=$START_VERIFIED" >> "$JOB_DIR/job_events.log"
    log "p2 run $i of ${#P2_RUN_IDS[@]}: $rid"
    rc=0
    run_gen "$cfg" "$rid" "${P2_ARGS[@]:2}" || rc=$?
    if [ "$rc" -ne 0 ]; then log "run failed ($rid, status $rc)"; FAILED_RUNS=$((FAILED_RUNS + 1)); fi
    na=$(run_dirs_count); rd="none"
    [ "$na" -gt "$nb" ] && rd=$(tail -n 1 "$JOB_DIR/run_dirs_${RUN_TAG:-$MODE}.txt")
    printf '%s\t%s\t%s\n' "$rid" "$rd" "$rc" >> "$JOB_DIR/p2_runs.tsv"
    echo "$(date +%T) p2 run end run_id=$rid status=$rc run_dir=$rd" >> "$JOB_DIR/job_events.log"
    log "p2 run $rid: status $rc, run directory $rd"
  done
}

# p2_post_run_check: after the last run, the flush and canary check whose verdict the stop-rule shakedown reads (FA Sec. 7.4 line
# 1233 (iv), "the glue's flush and canary check after the run reports verified=true"; plan J6). As between_runs: sleep GAP_S so
# that the engine drains the requests cancelled at the end of the run, then reset_and_verify. Its verdict is reported, in the job
# log and in job_events.log, and does not end the job: a failed flush after the last run reaches no later run (FA Sec. 7.4 lines
# 1236-1238), and the runs of the job are complete by then. STRICT_FLUSH is 0 for this one call only.
p2_post_run_check() {
  local last="${P2_RUN_IDS[${#P2_RUN_IDS[@]}-1]}" strict="${STRICT_FLUSH:-1}"
  log "after the last run ($last): sleeping ${GAP_S}s, then the flush and canary check (FA Sec. 7.4 line 1233 (iv))"
  sleep "$GAP_S"
  STRICT_FLUSH=0
  reset_and_verify
  STRICT_FLUSH="$strict"
  echo "$(date +%T) p2 post-run check after run_id=$last: verified=$START_VERIFIED $START_DETAIL" >> "$JOB_DIR/job_events.log"
  log "post-run flush and canary check after $last: verified=$START_VERIFIED ($START_DETAIL)"
  START_VERIFIED=false; START_DETAIL="no verified reset since the post-run check"
}

# ------------------------------------------------------------------ driver
# p2_job_main: job_main of common.sh (lines 621-705) for MODE=p2. The setup up to check_engine_flags is job_main's, line for line,
# without the defaults and checks that only other modes use (SEEDS, POP, the run lengths of the stage 1 modes, E2_CONFIG); then
# the registration check of every run, then launch_engine and the health checks as in job_main, then the runs, the post-run
# check and job_main's closing line "all runs finished (N failed)" (FA Sec. 7.4 line 1228; plan J7). No per-job analysis is run.
p2_job_main() {
  REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
  cd "$REPO_DIR" || die "cannot cd to $REPO_DIR"
  [ "${MODE:-}" = "p2" ] || die "p2_job_main needs MODE=p2, got '${MODE:-}'"
  if [ -z "${PORT:-}" ]; then          # derive a port from the job id; skip ports that are already bound (shared node)
    PORT=$((20000 + ${SLURM_JOB_ID:-$$} % 20000)); local tries=0
    while port_in_use "$PORT" && [ "$tries" -lt 50 ]; do PORT=$((PORT + 1)); tries=$((tries + 1)); done
  fi
  port_in_use "$PORT" && die "port $PORT is already in use by another process; pick another PORT"
  : "${RESULTS_ROOT:=results}"
  : "${SEEDS:=}"                       # printed by banner only; the seeds of a p2 job are the list's
  : "${GAP_S:=180}"
  : "${RUN_OVERHEAD_S:=150}"; : "${TIME_MARGIN_S:=600}"; : "${STARTUP_ALLOW_S:=600}"
  : "${SERVED_MODEL:=${MODEL:-Qwen/Qwen2.5-7B-Instruct}}"
  : "${STRICT_FLUSH:=1}"
  export STRICT_FLUSH
  case "${OUTPUT_FEEDBACK:-}" in
    server|synthetic) ;;
    *) die "OUTPUT_FEEDBACK must be server|synthetic, got '${OUTPUT_FEEDBACK:-}'" ;;
  esac
  : "${REQUEST_TOKEN_IDS:=$([ "$OUTPUT_FEEDBACK" = "server" ] && echo true || echo false)}"
  warn_synthetic_feedback
  BASE_URL="http://127.0.0.1:$PORT"
  TS=$(date +%Y%m%d-%H%M%S)
  JOB_DIR="$RESULTS_ROOT/nova_job_logs/${SLURM_JOB_ID:-local}-$TS"
  mkdir -p "$JOB_DIR" "$REPO_DIR/logs"
  SERVER_LOG="$JOB_DIR/server.log"
  HW="$(hardware_string)"
  export AGENTLOAD_HARDWARE="$HW"
  require_set ENV_GEN
  local v; for v in $(engine_required_vars); do require_set "$v"; done
  trap 'stop_server' EXIT
  trap 'exit 143' TERM INT
  banner 2>&1 | tee "$JOB_DIR/banner.txt"
  p2_banner 2>&1 | tee -a "$JOB_DIR/banner.txt"
  record_environment
  local rc=0
  check_engine_flags > "$JOB_DIR/flag_check.txt" 2>&1 || rc=$?
  cat "$JOB_DIR/flag_check.txt"
  [ "$rc" -eq 0 ] || die "engine flag/env-var check failed (STRICT_FLAGS=${STRICT_FLAGS:-1}); see $JOB_DIR/flag_check.txt"
  p2_register_runs
  validate_mode_inputs
  p2_time_budget pre
  launch_engine
  wait_health "$BASE_URL$HEALTH_PATH" "${HEALTH_TIMEOUT_S:-900}"
  if declare -F engine_post_health_check >/dev/null; then engine_post_health_check || die "engine post-health check failed (see $SERVER_LOG)"; fi
  verify_served_model
  p2_time_budget post
  start_gpu_monitor
  p2_probe
  reset_and_verify
  p2_run_all
  p2_post_run_check
  log "all runs finished ($FAILED_RUNS failed); results under $RESULTS_ROOT (job log dir $JOB_DIR)"
  [ "$FAILED_RUNS" -eq 0 ] || exit 1
}
