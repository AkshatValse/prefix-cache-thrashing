#!/usr/bin/env bash
# MODE=runlist of the Delta job path: the runs of ONE named job of ONE committed run list, in listed order, each on a fresh engine and each
# followed by the same after-run check. Sourced by slurm/delta_common.sh (functions only; delta_main calls delta_rl_prepare and mode_runlist),
# never run alone. Specification: COORD/icml-2027/RUNLIST_SPEC_2026-11-16.md Sec. 3 and 4; the format and the tools it calls: slurm/delta/
# runlist.py and slurm/delta/verify_tree.py; what the job leaves and how to submit it: notes/DELTA_BRINGUP_2026-11-14.md Sec. 14.
#
# Submission variables: RUNLIST (path relative to the repository top), RUNLIST_SHA256, RUNLIST_JOB, TREE_SHA256 (the sha256 of
# MANIFEST.sha256; required when the list's pin is strict). Everything else of the engine, the model, the pool, the context length, the
# sampler interval and the burn and probe numbers comes from the list's header; a variable of the submission that disagrees with it is a
# refusal (exit status 2, closing line status=refused); so are OUTPUT_FEEDBACK, REQUEST_TOKEN_IDS, ATTN_BACKEND, RUN_TAG and LPM_INF at anything but
# their registered value, and a results root that is not DELTA_RL_STATE_ROOT (the markers must always be found in the same folder).
#
# BLINDNESS. Nothing of a load run's outcome reaches the job log or the terminal: what the load generator prints goes to gen_stdout.txt
# of the run's folder, the output of every after-run step goes to arc_<step>.out there, and the engine log's last lines are not printed
# after a load has run on that engine. The job log gets run ids and the words "load started"
# and "load finished" (the second without a time stamp): never a load's end time, duration or exit status, the result of R2, or the name or exit
# status of an after-run step; those are in arc_steps.tsv, arc_record.json and run_ledger.tsv (sealed files, design A.1 and C.1). Every step after the load
# also lasts a CONSTANT time in a STRICT list (delta_rl_pad_on), so no time stamp of a phase-1 file dates an after-run step.
#
# Markers (directories, so that mkdir is the atomic test): $RESULTS_ROOT/runlist_state/<list_id>/<run_id>/{started,done,cut,skipped_time,skipped_date}
# each holding info.txt (job id, node, time). Node claims (format /2, a job with a node_group): $RESULTS_ROOT/runlist_state/_nodes/<node_group>/<node>/,
# made just BEFORE a run's started marker (once its engine is up) and never released. Keep bash-3.2 compatible (no mapfile, no associative arrays).
#
# Round R2a (format /2): ENGINE_LABEL from the header; the node check after the job check; the start gate after Part G of the start; the per-run
# last-date gate with the run's planned seconds; engine_alive.tsv; the log lines that name no outcome (R2_SPEC Sec. 1, design D.4, B.2, E.5, A.1).

# The fixed engine warm-up of every run (specification Sec. 3.1 step 2; fix round 3, B2): the arguments of ONE call of cost_sweep.py and the call's own
# time limit in seconds (--max-seconds). The cells: one cold prefill of 16384 tokens (a chain of two full chunks); no single hit cell; one hit-batch
# cell (8 cache hits of 2048 prefix tokens and 550 new ones, held back behind a 16384-token blocker so that they are prefilled together: the batch cut
# by the chunk limit); two decode cells, 32 sequences of 512 tokens generating 80 and 192 sequences of 300 tokens generating 40 (beyond the engine's
# decode graphs, which stop at a batch of 160); one repeat. The second decode cell is --decode-cell, a repeatable option that adds single decode cells,
# because the decode grid has one --decode-tokens for every cell. The header's pre_s covers the call; the wrapper's cap (below) stays 120 s. Why these
# cells: in job 24054636 the kernel _small_copy_kernel was loaded again at the first batch of several sequences and at the first batch cut by the chunk
# limit, minutes into serving; a run's own load must not be the first to do that. It is NOT read from the environment: the line below is an
# assignment. FROZEN with the instrument files: a change repeats C0R. (R2_SPEC Sec. 1 item 4: S5, S6 and S7 count the lines "device-loaded after
# serving started" after the started marker, and the seconds the warm-up took; the warm-up is extended HERE, once, if there are any, and only then is
# this line frozen.)
DELTA_RL_WARM_ARGS="--cold-lengths 16384 --hit-prefixes , --decode-r 32 --decode-ctx 512 --decode-tokens 80 --decode-cell 192:300:40 --hitbatch-k 8 --hitbatch-prefixes 2048 --hitbatch-new 550 --reps 1 --settle-s 1 --max-seconds 85"
# the timing knobs a submission may still set: their defaults (the values of slurm/delta_common.sh; a test pins the two tables to each other).
# A strict list refuses a submission that sets any of them to another value (delta_rl_pin_rules); every list writes their values in force to
# runlist_settings.txt.
DELTA_RL_KNOB_DEFAULTS="IDLE_S:10 HEALTH_TIMEOUT_S:1800 PROBE_LOG_WAIT_S:2 PROBE_EACH_S:10 BURN_SMI_INTERVAL_S:1 HEALTH_POLL_S:5"
DELTA_RL_ACTIVE=""            # the run between its started marker and its done marker (TERM and any exit give it the marker cut)
DELTA_RL_STOP=""              # why the job goes on with no further run (a start that failed twice, a GPU still held, ...)
DELTA_RL_GEN_PID=""; DELTA_RL_STEP_PID=""; DELTA_RL_WATCH_PID=""
DELTA_RL_TOTAL=""; DELTA_RL_PLANNED_S=0; DELTA_RL_STATE=""; DELTA_RL_LIST=""; DELTA_RL_ID=""
DELTA_TAIL_BLOCKED=0

# ================================================================================================ small helpers
delta_rl_iso() { date -u +%Y-%m-%dT%H:%M:%SZ; }
delta_rl_tool() {   # delta_rl_tool SUBCOMMAND LIST ARGS...: slurm/delta/runlist.py, the repository top for the check of the config files
  # The tool's lines end in a carriage return when its python is a Windows one (a test on a PC); no field of any output holds one.
  local sub="$1" list="$2"; shift 2
  "$DELTA_TOOL_PY" -I "$DELTA_TOOLS/runlist.py" "$sub" "$list" "$@" --repo "$REPO_DIR" | tr -d '\r'
}
delta_rl_h() {   # delta_rl_h KEY: a value of the list's header (runlist_header.txt: "dotted.key<TAB>value"), empty for a null
  awk -F'\t' -v k="$1" '$1 == k { print substr($0, length(k) + 2); exit }' "$JOB_DIR/runlist_header.txt"
}
delta_rl_same() {   # delta_rl_same A B: equal as text, or as numbers when both are
  [ "$1" = "$2" ] && return 0
  awk -v a="$1" -v b="$2" 'BEGIN { if (a ~ /^-?[0-9]+(\.[0-9]+)?$/ && b ~ /^-?[0-9]+(\.[0-9]+)?$/ && a + 0 == b + 0) exit 0; exit 1 }'
}
delta_rl_sha256_full() {
  local h=""
  if command -v sha256sum >/dev/null 2>&1; then h=$(sha256sum "$1" 2>/dev/null | cut -d' ' -f1)
  elif command -v shasum >/dev/null 2>&1; then h=$(shasum -a 256 "$1" 2>/dev/null | cut -d' ' -f1); fi
  echo "${h:-unavailable}"
}
delta_rl_bg_pids() {   # the pids of what runs beside the job script (a load generator, an after-run step, its watcher) and their children
  local p
  for p in ${DELTA_RL_GEN_PID:-} ${DELTA_RL_STEP_PID:-} ${DELTA_RL_WATCH_PID:-}; do echo "$p"; delta_pids_below "$p"; done
}
delta_rl_kill_tree() { local kids; kids=$(delta_pids_below "$1"); kill "$1" $kids 2>/dev/null || true; sleep 1; kill -9 "$1" $kids 2>/dev/null || true; return 0; }
delta_rl_ms() { echo $(( $(date +%s%N) / 1000000 )); }      # milliseconds since the epoch (GNU date)
# A tree that is a test of the job script on a PC (the mock engine, the stand-in nvidia-smi): it holds the file DELTA_TEST_TREE at its top. No
# registered tree holds it (the manifest of a registered tree comes from the committed files, and a file added to a deployed copy makes verify_tree
# report EXTRA under pin strict), so a submission cannot switch the engine rules below off with a variable; only a test tree can.
delta_rl_test_tree() { [ "$DELTA_ENGINE" = "mock" ] && [ -f "$REPO_DIR/DELTA_TEST_TREE" ]; }
# CONSTANT TIME (blindness, design C.1): every step of a run after its start takes the same time whatever happened. A capped step R1..R7 ends
# DELTA_RL_PAD_ALLOW_MS after its cap has elapsed (a step that ended early waits; one that was cut at its cap is killed within the allowance), and R0
# ends the same after nominal + R0's cap. So the time stamps of phase 1 (done and cut markers, the start and end of the after-run probe and burn, the
# mtime of generator_out_dir.txt, the next line of the log, sacct's End) carry no duration of an after-run step. The allowance is 2 s per step
# (8 per run) beyond the plan's caps; the plan's R-TIME slack (start_s + 120 s) covers it. The constant time belongs to STRICT lists: the pin of the
# list (its header, which is read in delta_rl_prepare_list; before that nothing pads) decides, and a list with pin record runs its after-run steps with
# their caps and no padding (R0 leaves its loop when the generator has exited). A strict list's plan holds the padded check: runlist.py refuses a strict
# list whose allow.after_s is below the sum of its caps. Only a test tree may switch the padding off (DELTA_RL_NO_PAD=1) so that a mock-engine test
# does not wait out every cap.
DELTA_RL_PAD_ALLOW_MS=2000
# The decision is taken ONCE, in delta_rl_prepare_list right after the header has validated (delta_rl_decide_pad), and kept in DELTA_RL_PAD (1 pad, 0 no
# pad, empty: the list has not been read yet, so nothing pads). It is not read from the header file again: a header that could not be read later (a
# transient error of the shared file system) would otherwise leave one step of a strict list unpadded without a word. runlist_settings.txt's pad= word
# is written from the same variable.
DELTA_RL_PAD=""
delta_rl_decide_pad() {
  local pin
  pin=$(delta_rl_h pin)
  case "$pin" in
    strict) DELTA_RL_PAD=1 ;;
    record) DELTA_RL_PAD=0 ;;
    *) delta_refuse "the pin of the list's header cannot be read (got '$pin'): the constant time of the after-run steps depends on it, so the job does not start" ;;
  esac
  if [ "$DELTA_RL_PAD" = "1" ] && delta_rl_test_tree && [ -n "${DELTA_RL_NO_PAD:-}" ]; then DELTA_RL_PAD=0; fi
  return 0
}
delta_rl_pad_on() { [ "${DELTA_RL_PAD:-}" = "1" ]; }
delta_rl_pad_until() { local t="$1"; while [ "$(delta_rl_ms)" -lt "$t" ]; do sleep 0.1; done; return 0; }   # t in milliseconds

# ---- markers
delta_rl_marker() {   # delta_rl_marker RUN_ID NAME [TEXT]: make the marker; 0 made, 1 it exists already, 2 the folder cannot be made
  local d="$DELTA_RL_STATE/$1"
  mkdir -p "$d" 2>/dev/null || return 2
  mkdir "$d/$2" 2>/dev/null || return 1
  echo "job=${SLURM_JOB_ID:-local} node=$(hostname) time=$(delta_rl_iso) restart_count=${SLURM_RESTART_COUNT:-0}${3:+ $3}" > "$d/$2/info.txt"
  return 0
}
delta_rl_has_marker() { [ -d "$DELTA_RL_STATE/$1/$2" ]; }
delta_rl_counts() {   # "runs_done=N runs_total=M": the runs of this job that carry a done marker, and the runs the list gives it
  local d=0 rid rest o
  if [ -n "$DELTA_RL_STATE" ] && [ -s "$JOB_DIR/job_plan.tsv" ]; then
    while read -r o rid rest; do [ -d "$DELTA_RL_STATE/$rid/done" ] && d=$((d + 1)); done < "$JOB_DIR/job_plan.tsv"
  fi
  echo "runs_done=$d runs_total=${DELTA_RL_TOTAL:-unknown}"
}
delta_rl_on_exit_active() {   # the job ends (SIGTERM or anything else) while a run is between its started and done markers: cut
  [ -n "$DELTA_RL_ACTIVE" ] || return 0
  if delta_rl_has_marker "$DELTA_RL_ACTIVE" started && ! delta_rl_has_marker "$DELTA_RL_ACTIVE" done; then
    delta_rl_marker "$DELTA_RL_ACTIVE" cut "$1" || true
    echo "$(date +%T) run $DELTA_RL_ACTIVE: marker cut ($1)" >> "$JOB_DIR/job_events.log" 2>/dev/null || true
  fi
  return 0
}

# ================================================================================================ the checks before anything is spent
delta_rl_validate_vars() {   # called by delta_validate (after the banner and the hardware check)
  [ -n "${RUNLIST:-}" ] || delta_refuse "RUNLIST is not set (the path of the run list, relative to the repository top)"
  case "$RUNLIST" in /*|*\\*) delta_refuse "RUNLIST='$RUNLIST' must be a path relative to the repository top" ;; esac
  case "/$RUNLIST/" in */../*) delta_refuse "RUNLIST='$RUNLIST' must not contain '..'" ;; esac
  [ -f "$REPO_DIR/$RUNLIST" ] || delta_refuse "RUNLIST='$RUNLIST' is not a file of the repository copy $REPO_DIR"
  [ -n "${RUNLIST_JOB:-}" ] || delta_refuse "RUNLIST_JOB is not set (the name of the job of the list)"
  echo "${RUNLIST_SHA256:-}" | grep -Eq '^[0-9a-f]{64}$' || delta_refuse "RUNLIST_SHA256 must be the 64 lower-case hex digits of the list file's sha256, got '${RUNLIST_SHA256:-}'"
  if [ -n "${TREE_SHA256:-}" ]; then echo "$TREE_SHA256" | grep -Eq '^[0-9a-f]{64}$' || delta_refuse "TREE_SHA256 must be 64 lower-case hex digits, got '$TREE_SHA256'"; fi
  [ -z "${DELTA_ENVSET_GEN_EXTRA:-}" ] || delta_refuse "GEN_EXTRA is set ('$DELTA_ENVSET_GEN_EXTRA'): it would change the workload outside the list; the list's own --set words are the only ones"
  [ -z "${DELTA_ENVSET_DELTA_GPU_LIST:-}" ] || delta_refuse "DELTA_GPU_LIST is set: the GPUs of a run-list job are the first TP of the node"
  # the variables of the workload and of the engine that the header has no field for: set to anything but their registered value they
  # would change the runs outside the list (OUTPUT_FEEDBACK and REQUEST_TOKEN_IDS reach every generator call, ATTN_BACKEND the engine's
  # command line, RUN_TAG the name of the file that finds the generator's output, LPM_INF the engine's scheduler hook)
  local v want got
  for v in OUTPUT_FEEDBACK:server REQUEST_TOKEN_IDS:true ATTN_BACKEND:flashinfer RUN_TAG: LPM_INF:0; do
    want="${v#*:}"; v="${v%%:*}"
    eval "got=\${DELTA_ENVSET_$v:-}"
    [ -z "$got" ] || [ "$got" = "$want" ] || delta_refuse "$v is set ('$got'): it changes the runs outside the list; the list's own words and the registered defaults are the only settings (the registered value is '$want')"
  done
  return 0
}

# delta_rl_pin_rules: the rules that need the header (called once it is read: by delta_rl_prepare_list in the job and by the submit helper's
# check on the login node; a refusal exits 2). For a STRICT list, and with NO exception for the engine kind unless the tree is a test tree
# (delta_rl_test_tree: the mock engine AND the file DELTA_TEST_TREE at the top of the tree, which no registered tree has):
#  - the engine is the real one: DELTA_ENGINE=mock is refused (the stand-in can be made to print the registered version line, so the version check
#    alone would not stop it);
#  - the marker folder: the job that keeps the started markers of a list must always find the same folder, whatever the submission's DELTA_WORK or
#    DELTA_RESULTS; a second job on the same list with another root would see no marker and run everything again. The root of a strict list is
#    the script's constant DELTA_RL_STATE_ROOT_REGISTERED: a submission that sets DELTA_RL_STATE_ROOT to anything else is refused, so a matching
#    pair of variables cannot move the markers;
#  - the timing knobs (IDLE_S, HEALTH_TIMEOUT_S, PROBE_LOG_WAIT_S, PROBE_EACH_S, BURN_SMI_INTERVAL_S, HEALTH_POLL_S) change what the runs measure and
#    when; a submission that sets one to a value other than the script's default is refused;
#  - the variables that change a registered check or measurement without being in the list (DELTA_RL_CHECK_VARS: the wall time left, the flush
#    retries, the health and flush curl limits, the GPU wait, the hardware pattern, the program that reads the GPU's power and clocks, the python
#    of the tools and of the burn) may not be set at all (DELTA_SMI only to nvidia-smi).
# Every list writes what the submission set to runlist_settings.txt (delta_rl_apply_header).
DELTA_RL_CHECK_VARS="REMAINING_S_OVERRIDE FLUSH_TRIES FLUSH_RETRY_S FLUSH_CURL_MAX_S FLUSH_METHOD HEALTH_CURL_MAX_S DELTA_FREE_WAIT_S DELTA_HW_REF DELTA_SMI DELTA_TOOL_PY DELTA_BURN_PY"
delta_rl_pin_rules() {
  local pin kv var def got
  pin=$(delta_rl_h pin)
  if [ "$pin" = "strict" ] && ! delta_rl_test_tree; then
    [ "$DELTA_ENGINE" = "sglang" ] || delta_refuse "DELTA_ENGINE is '$DELTA_ENGINE' on a submission of the strict list $(delta_rl_h list_id): a strict list runs on the real engine only (a stand-in is for a test tree)"
    got="${DELTA_ENVSET_DELTA_RL_STATE_ROOT:-}"
    [ -z "$got" ] || [ "$got" = "$DELTA_RL_STATE_ROOT_REGISTERED" ] || delta_refuse "DELTA_RL_STATE_ROOT is set ('$got') on a submission of the strict list $(delta_rl_h list_id): the marker root of a strict list is the constant '$DELTA_RL_STATE_ROOT_REGISTERED' and nothing else; unset it (and DELTA_RESULTS and DELTA_WORK)"
    DELTA_RL_STATE_ROOT="$DELTA_RL_STATE_ROOT_REGISTERED"
    for kv in $DELTA_RL_KNOB_DEFAULTS; do
      var="${kv%%:*}"; def="${kv#*:}"
      eval "got=\${DELTA_ENVSET_$var:-}"
      [ -z "$got" ] || [ "$got" = "$def" ] || delta_refuse "$var is set ('$got') on a submission of the strict list $(delta_rl_h list_id): a timing knob of a strict list is the script's default ($def) and nothing else; unset it"
    done
    for var in $DELTA_RL_CHECK_VARS; do
      eval "got=\${DELTA_ENVSET_$var:-}"
      [ -z "$got" ] && continue
      [ "$var" = "DELTA_SMI" ] && [ "$got" = "nvidia-smi" ] && continue
      delta_refuse "$var is set ('$got') on a submission of the strict list $(delta_rl_h list_id): it changes a registered check or measurement outside the list, so a strict list takes the script's own value; unset it"
    done
  fi
  [ "$RESULTS_ROOT" = "$DELTA_RL_STATE_ROOT" ] || delta_refuse "the results root of this job is '$RESULTS_ROOT' (DELTA_RESULTS / DELTA_WORK), the marker root of run lists is '$DELTA_RL_STATE_ROOT': another root would hide the started markers of earlier jobs, so a run could be run twice; unset DELTA_RESULTS and DELTA_WORK"
  return 0
}

# delta_rl_apply_header: the engine settings, pool, context length, model, sampler interval, margin and burn and probe numbers are the
# header's. A variable the submission set and that is not the header's value is a refusal; every comparison goes to env_check.txt.
delta_rl_apply_header() {
  local pair var key hv ev bad="" f="$JOB_DIR/env_check.txt" k
  {
    echo "# MODE=runlist: these values come from the header of $RUNLIST (list_id $DELTA_RL_ID, job $RUNLIST_JOB)."
    echo "# A variable the submission set that is not the header's value is a refusal. variable<TAB>submission<TAB>header<TAB>result"
  } > "$f"
  for pair in MODEL:cell.model HF_REVISION:cell.hf_revision KV_TOKENS:cell.kv_tokens MEM_FRACTION:cell.mem_fraction \
              CONTEXT_LEN:cell.context_len POLICY:cell.policy REFRESH:cell.refresh ENGINE_EXTRA_ARGS:cell.engine_extra_args \
              SAMPLE_S:sample_s TIME_MARGIN_S:allow.margin_s GAP_S:after.drain_s PROBE_N:after.probe_n PROBE_TOKENS:after.probe_tokens \
              BURN_SIZE:after.burn_size BURN_WARMUP_S:after.burn_warmup_s BURN_DURATION_S:after.burn_duration_s BURN_ALONE:after.burn_alone; do
    var="${pair%%:*}"; key="${pair#*:}"
    hv=$(delta_rl_h "$key")
    eval "ev=\${DELTA_ENVSET_$var:-}"
    if [ -z "$ev" ]; then printf '%s\tunset\t%s\tapplied\n' "$var" "$hv" >> "$f"
    elif delta_rl_same "$ev" "$hv"; then printf '%s\t%s\t%s\tequal\n' "$var" "$ev" "$hv" >> "$f"
    else printf '%s\t%s\t%s\tDIFFERENT\n' "$var" "$ev" "$hv" >> "$f"; bad="$bad $var(submission='$ev' list='$hv')"; fi
    eval "$var=\"\$hv\""
  done
  if [ -n "$bad" ]; then delta_refuse "the submission's environment disagrees with the header of $RUNLIST:$bad (see $f); the engine settings, pool, context length, model and sampler interval are the list's"; fi
  [ "$DELTA_ENGINE" = "mock" ] || SERVED_MODEL="$MODEL"     # the mock engine serves under its own name; MODEL names the snapshot folder of hf_snapshot.txt
  export MODEL HF_REVISION KV_TOKENS MEM_FRACTION CONTEXT_LEN POLICY REFRESH ENGINE_EXTRA_ARGS SAMPLE_S TIME_MARGIN_S GAP_S PROBE_N PROBE_TOKENS \
         BURN_SIZE BURN_WARMUP_S BURN_DURATION_S BURN_ALONE
  STRICT_FLUSH=0; export STRICT_FLUSH     # the canary is recorded, never acted on (START_VERIFIED is read by the job itself)
  {
    echo "# settings of this job, from the header"
    echo "MODEL=$MODEL HF_REVISION=$HF_REVISION TP=$(delta_rl_h cell.tp) KV_TOKENS=$KV_TOKENS MEM_FRACTION=\"$MEM_FRACTION\" CONTEXT_LEN=$CONTEXT_LEN POLICY=$POLICY REFRESH=$REFRESH ENGINE_EXTRA_ARGS=\"$ENGINE_EXTRA_ARGS\""
    echo "SAMPLE_S=$SAMPLE_S TIME_MARGIN_S=$TIME_MARGIN_S drain_s=$GAP_S probe_n=$PROBE_N probe_tokens=$PROBE_TOKENS burn=$BURN_SIZE/$BURN_WARMUP_S/$BURN_DURATION_S alone=$BURN_ALONE"
    # what the list has no field for and the submission may not set (delta_rl_validate_vars): the values in force, so that all settings of a run are in one file
    echo "OUTPUT_FEEDBACK=$OUTPUT_FEEDBACK REQUEST_TOKEN_IDS=${REQUEST_TOKEN_IDS:-unset} ATTN_BACKEND=${ATTN_BACKEND:-flashinfer} RUN_TAG=${RUN_TAG:-none}"
    echo "results_root=$RESULTS_ROOT state_dir=$DELTA_RL_STATE marker_root_registered=$DELTA_RL_STATE_ROOT_REGISTERED"
    # the timing knobs in force (a submission may set them; a strict list refuses any but the default, delta_rl_pin_rules) and what the submission gave
    echo "IDLE_S=$IDLE_S HEALTH_TIMEOUT_S=$HEALTH_TIMEOUT_S PROBE_LOG_WAIT_S=$PROBE_LOG_WAIT_S PROBE_EACH_S=$PROBE_EACH_S BURN_SMI_INTERVAL_S=$BURN_SMI_INTERVAL_S HEALTH_POLL_S=$HEALTH_POLL_S"
    echo "defaults of the script: $DELTA_RL_KNOB_DEFAULTS"
    local kv2 vv2 gg2 given=""
    for kv2 in $DELTA_RL_KNOB_DEFAULTS DELTA_RL_STATE_ROOT:x; do vv2="${kv2%%:*}"; eval "gg2=\${DELTA_ENVSET_$vv2:-}"; [ -z "$gg2" ] || given="$given $vv2=$gg2"; done
    echo "set by the submission:${given:- none}"
    # the variables that change a registered check or measurement outside the list (a strict list refuses any of them, delta_rl_pin_rules)
    given=""
    for kv2 in $DELTA_RL_CHECK_VARS; do eval "gg2=\${DELTA_ENVSET_$kv2:-}"; [ -z "$gg2" ] || given="$given $kv2=$gg2"; done
    echo "check variables set by the submission:${given:- none}   (engine=$DELTA_ENGINE test_tree=$(delta_rl_test_tree && echo yes || echo no) pad=$(delta_rl_pad_on && echo yes || echo no))"
  } > "$JOB_DIR/runlist_settings.txt"
  log "settings from the list's header: $(sed -n 2p "$JOB_DIR/runlist_settings.txt")"
  log "                                 $(sed -n 3p "$JOB_DIR/runlist_settings.txt")"
  log "timing knobs: $(sed -n 6p "$JOB_DIR/runlist_settings.txt")"
}

# delta_rl_prepare_list: the list and the settings of the header, BEFORE record_environment: hf_snapshot.txt lists the snapshots of the
# header's model (MODEL), not of the default, and the job check compares its hash with the header's.
delta_rl_prepare_list() {
  local list="$JOB_DIR/runlist.jsonl" hdr="$JOB_DIR/runlist_header.txt" plan t
  cp "$REPO_DIR/$RUNLIST" "$list" || delta_refuse "cannot copy the run list $RUNLIST"
  # the list: every rule of the format, the config files and their sha256 against the repository copy
  if ! delta_rl_tool header "$list" > "$hdr" 2> "$JOB_DIR/runlist_load.err"; then
    delta_refuse "the run list $RUNLIST is not valid: $(head -c 500 "$JOB_DIR/runlist_load.err" | tr '\n' ' ')"
  fi
  DELTA_RL_LIST="$list"
  DELTA_RL_ID=$(delta_rl_h list_id)
  delta_rl_pin_rules       # the marker root and the timing knobs of a strict list (they need the header's pin)
  delta_rl_decide_pad      # the constant time of the after-run steps: decided once here (a strict list pads), refuses when the pin cannot be read
  plan=$(delta_rl_tool plan "$list" "$RUNLIST_JOB" 2> "$JOB_DIR/runlist_plan.err") || delta_refuse "the list has no job '$RUNLIST_JOB': $(head -c 300 "$JOB_DIR/runlist_plan.err" | tr '\n' ' ')"
  DELTA_RL_PLANNED_S=$(echo "$plan" | sed -n 's/.*planned_s=\([0-9][0-9]*\).*/\1/p')
  [ -n "$DELTA_RL_PLANNED_S" ] || delta_refuse "the planned seconds of job '$RUNLIST_JOB' could not be read from: $plan"
  delta_rl_tool runs "$list" "$RUNLIST_JOB" > "$JOB_DIR/job_plan.tsv" 2> "$JOB_DIR/runlist_plan.err" || delta_refuse "the runs of job '$RUNLIST_JOB' could not be read"
  DELTA_RL_TOTAL=$(grep -c . "$JOB_DIR/job_plan.tsv")
  DELTA_RL_STATE="$RESULTS_ROOT/runlist_state/$DELTA_RL_ID"
  mkdir -p "$DELTA_RL_STATE" || delta_refuse "cannot make the marker folder $DELTA_RL_STATE"
  log "run list $RUNLIST (list_id $DELTA_RL_ID, pin $(delta_rl_h pin)): job $RUNLIST_JOB, $DELTA_RL_TOTAL run(s), $plan"
  log "marker folder $DELTA_RL_STATE"
  delta_rl_apply_header
  t=$(delta_rl_h cell.tp)
  TP="$t"; GPU_LIST=$(delta_gpu_list_for "$t") || delta_refuse "no GPU list for TP=$t"
  ENGINE_NEEDS_NO_RADIX=0
  if awk -F'\t' '$4 == "off" { f = 1 } END { exit !f }' "$JOB_DIR/job_plan.tsv"; then ENGINE_NEEDS_NO_RADIX=1; fi
  export ENGINE_NEEDS_NO_RADIX
  # format /2: the label is the header's (cell.engine_label, which contains the policy: mu_curve finds its primary cell by it); a /1 list keeps its own
  ENGINE_LABEL="delta-runlist"
  if [ "$(delta_rl_h format)" = "delta_run_list/2" ]; then ENGINE_LABEL=$(delta_rl_h cell.engine_label); fi
  [ -n "$ENGINE_LABEL" ] || delta_refuse "the header of $RUNLIST gives no engine label"
  export ENGINE_LABEL
}

# delta_rl_job_check PHASE: one call of the tool's job check; PHASE is "pre" (before the flag check: everything but the engine's version
# line, which flag_check.txt does not hold yet) or "final". A refusal ends the job (exit 2); under pin record the differences are logged.
delta_rl_job_check() {
  local phase="$1" out="$JOB_DIR/job_record.json" rs part rc=0 pre="" cf="$JOB_DIR/job_check.txt"
  rs="${SLURM_RESTART_COUNT:-0}"; case "$rs" in ''|*[!0-9]*) rs=0 ;; esac
  part="${SLURM_JOB_PARTITION:-$DELTA_PARTITION}"
  [ "$phase" != "pre" ] || { pre="--before-flag-check"; cf="$JOB_DIR/job_check_pre.txt"; }
  delta_rl_tool job-check "$DELTA_RL_LIST" "$RUNLIST_JOB" --sha256 "$RUNLIST_SHA256" --time-limit "$DELTA_TIME_LIMIT" \
      --hardware-file "$JOB_DIR/hardware_string.txt" --env-dir "$JOB_DIR" --tree-check-file "$JOB_DIR/tree_check.txt" \
      ${TREE_SHA256:+--tree-sha256 "$TREE_SHA256"} --state-dir "$DELTA_RL_STATE" --restart-count "$rs" --partition "$part" \
      --account "${SLURM_JOB_ACCOUNT:-$DELTA_ACCOUNT}" --job-id "${SLURM_JOB_ID:-local}" --node "$(hostname)" --engine "$DELTA_ENGINE" --engine-expected "$(delta_rl_test_tree && echo mock || echo sglang)" $pre \
      --out "$out" > "$cf" 2>&1 || rc=$?
  cat "$cf"
  if [ "$rc" -ne 0 ]; then
    delta_refuse "the job check refused this job (pin $(delta_rl_h pin), exit $rc): $(grep '^MISMATCH' "$cf" | awk '{ print $2 }' | tr '\n' ' ')see $out"
  fi
  if grep -q '^MISMATCH' "$cf"; then
    log "WARNING: the job check found differences; pin is '$(delta_rl_h pin)', so they are recorded in $(basename "$out") and the job goes on"
  fi
  return 0
}

# delta_rl_prepare: after record_environment. Order: the environment hashes noted, the time budget, the tree, the job check (all but the
# engine's version line), the node check (format /2; a node refusal must not wait for the flag check either), THEN the flag check (it imports the engine
# and took about 3 minutes of node time on the A40 nodes: a refusal for a wrong list hash, tree, marker, date or node must not wait for it), then the job check again with the version line, which writes job_check.txt and the final job_record.json.
delta_rl_prepare() {
  local k tc=0 rs part
  for k in pip_freeze_sglang pip_freeze_swapp hf_snapshot; do
    printf '# observed sha256 of %s.txt of this job: %s (the header expects %s)\n' "$k" "$(delta_rl_sha256_full "$JOB_DIR/$k.txt")" "$(delta_rl_h "env.${k}_sha256")" >> "$JOB_DIR/env_check.txt"
  done
  delta_time_budget          # the planned seconds of the list; its margin_s is inside them
  # a restart is only for a preemptible partition
  rs="${SLURM_RESTART_COUNT:-0}"; case "$rs" in ''|*[!0-9]*) rs=0 ;; esac
  part="${SLURM_JOB_PARTITION:-$DELTA_PARTITION}"
  if [ "$rs" -gt 0 ]; then
    case "$part" in *-preempt) ;; *) delta_refuse "restart count $rs on partition '$part', which is not a -preempt partition: a run-list job is not run again there" ;; esac
  fi
  # the tree against its manifest (no git on the cluster), then every comparison of the job check into job_record.json
  "$DELTA_TOOL_PY" -I "$DELTA_TOOLS/verify_tree.py" "$REPO_DIR" --out "$JOB_DIR/tree_check.txt" > /dev/null 2> "$JOB_DIR/helper_verify_tree.err" || tc=$?
  log "tree check: $(grep -m1 '^result=' "$JOB_DIR/tree_check.txt" 2>/dev/null || echo "no result (verify_tree.py exit $tc: $(head -c 200 "$JOB_DIR/helper_verify_tree.err" 2>/dev/null | tr '\n' ' '))") $(grep -m1 '^files_listed=' "$JOB_DIR/tree_check.txt" 2>/dev/null)"
  delta_rl_job_check pre      # writes job_record.json (the final check overwrites it) and job_check_pre.txt
  delta_rl_node_check        # format /2: the node rules, right after the first job check and BEFORE the flag check (about 3 minutes of a whole node): a refusal leaves no flag_check.txt
  check_flags_or_die         # the flags of the launch command, and --disable-radix-cache when a run is cache-off, before any node time is spent
  delta_rl_job_check final
  DELTA_RL_CLAIM_DIR=$(delta_rl_tool node-claim "$DELTA_RL_LIST" "$RUNLIST_JOB" --hostname "$(hostname)" --state-root "$RESULTS_ROOT/runlist_state") \
      || delta_refuse "the node claim of job $RUNLIST_JOB could not be read from the list"
  return 0
}

# delta_rl_node_check (design B.2 step 2): this node must not be in the job's exclude_nodes and, when the job has a node_group, no run of the group
# may have begun on it (the claim folder $RESULTS_ROOT/runlist_state/_nodes/<node_group>/<node> exists). A refusal ends the job (exit 2, closing
# line status=refused reason=node_excluded|node_used node=<node>); it makes no marker and no claim (nothing began).
delta_rl_node_check() {
  local out rc=0 word host
  host=$(hostname)
  out=$(delta_rl_tool node-check "$DELTA_RL_LIST" "$RUNLIST_JOB" --hostname "$host" --state-root "$RESULTS_ROOT/runlist_state" 2>&1) || rc=$?
  echo "$out" > "$JOB_DIR/node_check.txt"
  if [ "$rc" -eq 0 ]; then log "node check: $out"; return 0; fi
  if [ "$rc" -eq 2 ]; then
    word="${out%% *}"
    case "$word" in node_excluded|node_used) ;; *) word="node_refused" ;; esac
    DELTA_REFUSE_REASON="$word node=$(echo "$host" | cut -d. -f1)"
    delta_refuse "this node is refused by the node rules of the list: $out (see $JOB_DIR/node_check.txt)"
  fi
  delta_refuse "the node check could not be made (exit $rc): $(echo "$out" | head -3 | tr '\n' ' ')"
}

# delta_rl_claim_node (design B.2 step 3): called JUST BEFORE a run's started marker is made, and after its engine is up. A job with a node_group (format /2)
# makes the folder $RESULTS_ROOT/runlist_state/_nodes/<node_group>/<node> (its path was read from the list once, in delta_rl_prepare) and adds a line to its
# info.txt; the claim is never released. A refused job, or one whose engine never started, claims nothing. Returns 1 when the claim cannot be written: the
# run is then not started (no started marker).
delta_rl_claim_node() {
  local d="${DELTA_RL_CLAIM_DIR:-}"
  [ -n "$d" ] && [ "$d" != "-" ] || return 0
  if mkdir -p "$d" 2>/dev/null && echo "job=${SLURM_JOB_ID:-local} run=$RL_RID list=$DELTA_RL_ID time=$(delta_rl_iso)" >> "$d/info.txt" 2>/dev/null; then
    echo "$(date +%T) run $RL_RID: node claimed: $d" >> "$JOB_DIR/job_events.log"
    return 0
  fi
  return 1
}

# delta_rl_start_gate (design D.4): after Part G of the job's start (speedcheck_G_start.json) and before the first run, when the header's start_gate
# is not null: speedcheck_verdict.py gate judges that one file against the frozen reference and tolerance. ok or gate_off: the job goes on.
# flagged, missing or erroneous: exit 2, closing line status=refused reason=slow_at_start node=<node>, no marker. The reading was taken before any
# run, so naming it in the log is not an outcome; its detail lines go to start_gate_detail.txt of the job folder.
delta_rl_start_gate() {
  local ref tol out rc=0
  ref=$(delta_rl_h start_gate.reference); tol=$(delta_rl_h start_gate.tolerance)
  if [ -z "$ref" ] || [ -z "$tol" ]; then echo "no start gate in the header" > "$JOB_DIR/start_gate.txt"; return 0; fi
  out=$("$DELTA_TOOL_PY" -I "$REPO_DIR/analysis/delta/speedcheck_verdict.py" gate --reference "$REPO_DIR/$ref" --tolerance-file "$REPO_DIR/$tol" \
        "$JOB_DIR/speedcheck_G_start.json" 2> "$JOB_DIR/start_gate_detail.txt" | tr -d '\r' | head -1) || rc=$?
  echo "$out" > "$JOB_DIR/start_gate.txt"
  case "$out" in
    ok|gate_off) if [ "$rc" -eq 0 ]; then log "start gate: $out"; return 0; fi ;;      # the word AND the exit status 0: a crashed gate that printed ok is no pass
  esac
  DELTA_REFUSE_REASON="slow_at_start node=$(hostname | cut -d. -f1)"
  delta_refuse "the start gate refused this node: ${out:-no answer} (detail in $JOB_DIR/start_gate_detail.txt)"
}

# ================================================================================================ one engine start
delta_rl_wait_health() {   # delta_rl_wait_health URL LIMIT_S: 0 healthy, 1 the engine died, 2 not healthy in time (common.sh's wait_health, without die)
  local url="$1" limit="$2" t0; t0=$(date +%s)
  while :; do
    if [ -n "$SERVER_PID" ] && ! kill -0 "$SERVER_PID" 2>/dev/null; then DELTA_RL_START_REASON="the engine process died during start-up"; return 1; fi
    if curl -sf -m "${HEALTH_CURL_MAX_S:-10}" -o /dev/null "$url"; then
      if [ -n "$SERVER_PID" ] && ! kill -0 "$SERVER_PID" 2>/dev/null; then DELTA_RL_START_REASON="health answered but the engine pid is dead (a foreign process owns the port)"; return 1; fi
      log "healthy: $url after $(( $(date +%s) - t0 ))s"; return 0
    fi
    [ $(( $(date +%s) - t0 )) -lt "$limit" ] || { DELTA_RL_START_REASON="not healthy after ${limit}s"; return 2; }
    sleep "${HEALTH_POLL_S:-5}"
  done
}
delta_rl_verify_model() {   # 0 when the engine lists the model it should serve
  local body
  body=$(curl -sf -m "${HEALTH_CURL_MAX_S:-10}" "$BASE_URL/v1/models") || { DELTA_RL_START_REASON="cannot read $BASE_URL/v1/models"; return 1; }
  case "$body" in *"\"$SERVED_MODEL\""*) return 0 ;; esac
  DELTA_RL_START_REASON="the engine does not list the model '$SERVED_MODEL'"
  return 1
}

delta_rl_start_attempt() {   # delta_rl_start_attempt N: one engine start in the run's folder; 0 up and verified, 1 failed (DELTA_RL_START_REASON)
  local lim need t0 kv mf
  DELTA_RL_START_REASON=""; DELTA_TAIL_BLOCKED=0; DELTA_RL_MEM_OBS=""
  SERVER_LOG="$RL_DIR/server.log"; : > "$RL_DIR/startup.txt"; rm -f "$RL_DIR/pool.txt"
  lim=$(delta_health_limit); need=$(delta_rl_h allow.start_s); [ "$HEALTH_TIMEOUT_S" -lt "$need" ] && need="$HEALTH_TIMEOUT_S"
  # one start attempt costs at most the plan's start_s: the plan's R-TIME slack (start_s + 120 s) assumes that a failed attempt did not cost more
  [ "$lim" -le "$(delta_rl_h allow.start_s)" ] || lim=$(delta_rl_h allow.start_s)
  if [ "$lim" -lt "$need" ]; then
    DELTA_RL_START_REASON="not started: the start-up limit the wall time leaves is ${lim}s, the plan needs ${need}s"
    echo "$(date +%T) run $RL_RID start attempt $1: $DELTA_RL_START_REASON" >> "$JOB_DIR/job_events.log"
    return 1
  fi
  log "run $RL_RID: engine start $1, limit ${lim}s (wall time left $(remaining_seconds)s, reserved after the start ${DELTA_AFTER_START_S}s, margin ${TIME_MARGIN_S}s), radix=$RADIX"
  t0=$(date +%s)
  echo "$(date +%T) run $RL_RID launch attempt $1 tp=$TP gpus=$GPU_LIST radix=$RADIX" >> "$JOB_DIR/job_events.log"
  launch_engine
  delta_rl_wait_health "$BASE_URL$HEALTH_PATH" "$lim" || return 1
  if declare -F engine_post_health_check >/dev/null; then engine_post_health_check || { DELTA_RL_START_REASON="engine post-health check failed"; return 1; }; fi
  delta_rl_verify_model || return 1
  DELTA_RL_START_S=$(( $(date +%s) - t0 ))
  echo "startup_s=$DELTA_RL_START_S tp=$TP model=$MODEL attempt=$1" >> "$RL_DIR/startup.txt"
  STAGE_DIR="$RL_DIR"
  delta_write_pool || true
  DELTA_RL_POOL=$(engine_pool_tokens); DELTA_RL_POOL_DIFFERS=0
  # the memory fraction the engine logged, beside the pool (R2_SPEC Sec. 1 item 1): recorded in run_record.json (engine.mem_fraction_observed and
  # engine.mem_fraction_differs), never a refusal; "-" when the log has none
  DELTA_RL_MEM_OBS=$(delta_server_arg_value "$SERVER_LOG" mem_fraction_static); DELTA_RL_MEM_OBS="${DELTA_RL_MEM_OBS:--}"
  mf=$(delta_rl_tool mem-check "$DELTA_RL_LIST" "$DELTA_RL_MEM_OBS" 2>/dev/null) || mf=""
  case "$mf" in
    mem_fraction_differs=1*)
      echo "$(date +%T) run $RL_RID mem_fraction_differs: $mf" >> "$JOB_DIR/job_events.log"
      log "run $RL_RID: mem_fraction_differs ($mf): recorded, not a refusal" ;;
  esac
  kv=$(delta_rl_h cell.kv_tokens)
  if [ "$kv" != "native" ] && [ "$DELTA_RL_POOL" != "$kv" ]; then
    DELTA_RL_POOL_DIFFERS=1
    echo "$(date +%T) run $RL_RID pool_differs: the engine's pool is ${DELTA_RL_POOL:-not found}, the list's kv_tokens is $kv" >> "$JOB_DIR/job_events.log"
    log "run $RL_RID: pool_differs (pool ${DELTA_RL_POOL:-not found}, list $kv): recorded, not a refusal"
  fi
  return 0
}
delta_rl_start_engine() {   # the start with ONE retry; 0 up, 1 failed twice, 2 failed and a GPU is still held
  local n=1
  DELTA_RL_START_ATTEMPTS=0
  while [ "$n" -le 2 ]; do
    DELTA_RL_START_ATTEMPTS=$n
    if delta_rl_start_attempt "$n"; then DELTA_TAIL_BLOCKED=1; return 0; fi
    log "run $RL_RID: engine start attempt $n failed: $DELTA_RL_START_REASON"
    echo "$(date +%T) run $RL_RID start attempt $n failed: $DELTA_RL_START_REASON" >> "$JOB_DIR/job_events.log"
    delta_engine_down > /dev/null 2>&1 || return 2
    if [ "$n" -lt 2 ] && [ -f "$RL_DIR/server.log" ]; then mv "$RL_DIR/server.log" "$RL_DIR/server_attempt$n.log"; fi
    n=$((n + 1))
  done
  return 1
}

# ================================================================================================ steps with a cap
# delta_rl_capped CAP OUTFILE CMD...: CMD (a function or a program) runs in a subshell with its output in OUTFILE; after CAP seconds it and
# what it started are killed. 124 when that happened. A subshell, because the job script has to stay alive whatever the step does; so a
# step cannot change a variable of the job (the callers hand over what they need through files).
delta_rl_capped() {
  local cap="$1" out="$2" rc=0 flag="$2.timeout" pid; shift 2
  rm -f "$flag"
  ( "$@" ) > "$out" 2>&1 < /dev/null 6>&- 7>&- &       # fds 6 and 7 are the job's own stdout and stderr: an orphan must not hold them open
  pid=$!; DELTA_RL_STEP_PID=$pid
  ( dl=$(( $(delta_rl_ms) + cap * 1000 )); while [ "$(delta_rl_ms)" -lt "$dl" ]; do sleep 0.2; kill -0 "$pid" 2>/dev/null || exit 0; done
    : > "$flag"; delta_rl_kill_tree "$pid" ) > /dev/null 2>&1 < /dev/null 6>&- 7>&- &
  DELTA_RL_WATCH_PID=$!
  wait "$pid" || rc=$?
  kill "$DELTA_RL_WATCH_PID" 2>/dev/null || true
  wait "$DELTA_RL_WATCH_PID" 2>/dev/null || true
  DELTA_RL_STEP_PID=""; DELTA_RL_WATCH_PID=""
  if [ -f "$flag" ]; then rc=124; rm -f "$flag"; fi
  return "$rc"
}
delta_rl_step_row() {   # delta_rl_step_row STEP START END RC: one line of arc_steps.tsv, and NOTHING else: the name and the exit status of an after-run
  # step are no signal of the job's own health (a timeout of R2, R3 or R4 can depend on the engine's state after the load), so they stay in
  # arc_steps.tsv and arc_record.json (sealed) and reach neither the job log, nor job_events.log, nor the closing line, nor its status
  local res=ok
  case "$4" in 0) ;; 124) res=timeout ;; *) res=failed ;; esac
  printf '%s\t%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" "$res" >> "$RL_DIR/arc_steps.tsv"
  return 0
}
delta_rl_arc_step() {   # delta_rl_arc_step STEP CMD...: one step of the after-run check with its cap; never stops the steps after it
  local step="$1" cap t0 t1 rc=0 ms0; shift
  cap=$(delta_rl_h "after.caps_s.$step")
  t0=$(delta_rl_iso); ms0=$(delta_rl_ms)
  delta_rl_capped "$cap" "$RL_DIR/arc_$step.out" "$@" || rc=$?
  t1=$(delta_rl_iso)
  delta_rl_step_row "$step" "$t0" "$t1" "$rc"
  # constant time: the step ends its cap plus the allowance after it began, whether it finished at once, ran to its cap or was cut at it
  ! delta_rl_pad_on || delta_rl_pad_until $(( ms0 + cap * 1000 + DELTA_RL_PAD_ALLOW_MS ))
  return 0
}

# the bodies of the steps that are more than one command (they run in the step's subshell)
delta_rl_r2() {   # idle, flush, canary: the result is written to the step's own file arc_R2.out (sealed), not to job_events.log
  STRICT_FLUSH=0; sleep "$IDLE_S"; reset_and_verify; echo "idle and flushed: verified=$START_VERIFIED"
}
delta_rl_r3() {   # the fixed warm-up: the prefill loop for warm_s, then the flush
  local rc=0 warm; warm=$(delta_rl_h after.warm_s); STRICT_FLUSH=0
  if [ "$warm" -gt 0 ]; then
    "$DELTA_TOOL_PY" "$DELTA_TOOLS/probe_prefill.py" --base-url "$BASE_URL" --model "$SERVED_MODEL" --out "$JOB_DIR/arc_warm_${RL_RID}.json" \
        --run arc_warm --when "$RL_RID" --tokens "$PROBE_TOKENS" --duration-s "$warm" --warmup-n 0 --log-wait-s 0 || rc=$?
  fi
  flush_cache || rc=$?
  return "$rc"
}
delta_rl_r4() { delta_probe arc "$RL_RID" "$RL_DIR/arc_R4_engine_lines.txt"; }   # the engine's prefill lines go to this SEALED file, not into speedcheck_P_arc_<id>.json
delta_rl_r5() { delta_engine_down; }
delta_rl_r6() { delta_burn "after_$RL_RID"; }
delta_rl_r7() {   # the run record (with R7 shown as it will be) and the done marker
  local tmp="$RL_DIR/arc_steps_with_r7.tsv" now; now=$(delta_rl_iso)
  { cat "$RL_DIR/arc_steps.tsv"; printf 'R7\t%s\t%s\t0\tok\n' "$now" "$now"; } > "$tmp"
  delta_rl_record done "$tmp" || return 1
  rm -f "$tmp"
  delta_rl_marker "$RL_RID" done || return 1
}

delta_rl_record() {   # delta_rl_record STATE STEPS_FILE: run_record.json of this run
  local meta="" out="$RL_DIR/run_record.json"
  [ -z "${DELTA_RL_META:-}" ] || meta="$DELTA_RL_META/meta.json"
  delta_rl_tool record "$DELTA_RL_LIST" "$RL_RID" --out "$out" --job-id "${SLURM_JOB_ID:-local}" --node "$(hostname)" --state "$1" \
      --start-attempts "${DELTA_RL_START_ATTEMPTS:--}" --engine-start-s "${DELTA_RL_START_S:--}" --pool-tokens "${DELTA_RL_POOL:--}" \
      --pool-differs "${DELTA_RL_POOL_DIFFERS:--}" --start-verified "${DELTA_RL_START_VERIFIED:--}" \
      --load-start "${DELTA_RL_LOAD_START:--}" --load-end "${DELTA_RL_LOAD_END:--}" --load-rc "${DELTA_RL_LOAD_RC:--}" \
      ${DELTA_RL_MEM_OBS:+--mem-fraction-observed "$DELTA_RL_MEM_OBS"} ${2:+--steps-file "$2"} ${meta:+--meta-json "$meta"} > /dev/null
}

delta_rl_gpus_held() {   # 0 when a process still holds a GPU (nothing is killed here)
  command -v nvidia-smi >/dev/null 2>&1 || return 1
  [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' \r\n')" ]
}

# ================================================================================================ one run
delta_rl_warmup() {   # the fixed engine warm-up of the run (specification Sec. 3.1 step 2): one call of cost_sweep.py with the cells of DELTA_RL_WARM_ARGS
  mkdir -p "$RL_DIR/warm"
  "$DELTA_TOOL_PY" "$DELTA_TOOLS/cost_sweep.py" --base-url "$BASE_URL" --model "$SERVED_MODEL" --out-dir "$RL_DIR/warm" --server-log "$SERVER_LOG" \
      $DELTA_RL_WARM_ARGS > "$RL_DIR/warm/stdout.txt" 2>&1
}

# delta_rl_alive_row: one row of engine_alive.tsv of the run: epoch seconds, whether the engine's process is alive (yes|no) and whether the engine's port
# accepts a TCP connection within 2 s (up|down). The connection is accepted by the kernel from the listen backlog, so the answer does NOT go through the
# server's event loop, its tokenizer manager or its scheduler and cannot follow the load's queue (an HTTP answer might: GET / and /health of SGLang 0.5.22
# are not known to be independent of them). No header line. What the two HTTP requests answer goes to the SEALED file arc_alive_http.tsv: epoch seconds,
# the status of the health URL and the status of GET / (look at both on S5/S6: they say which handler is independent of the load). The rows are written on
# a FIXED schedule (a row at the start of the load and every 10 s until nominal = the load's start + duration_s + gen_tail_s, and one at nominal) in a
# STRICT list, whether or not the generator has exited: the last row does not date the generator's exit. In a RECORD list (no padding) the loop leaves
# when the generator has exited: the schedule goes on while the generator is alive, there is no row at nominal and none after the exit, so the last
# row follows the exit. The classification reads the rows up to t_end_s + 10.
delta_rl_alive_row() {
  local alive=no code root up=down ts
  ts=$(date +%s); DELTA_RL_ALIVE_TS="$ts"          # the row's time is taken BEFORE the requests: two rows are at least the loop's 10 s apart
  if [ -n "${SERVER_PID:-}" ] && kill -0 "$SERVER_PID" 2>/dev/null; then alive=yes; fi
  if command -v timeout >/dev/null 2>&1; then
    timeout 2 bash -c 'exec 3<>"/dev/tcp/127.0.0.1/$1"' _ "$PORT" >/dev/null 2>&1 && up=up
  else
    (exec 3<>"/dev/tcp/127.0.0.1/$PORT") >/dev/null 2>&1 && up=up
  fi
  printf '%s\t%s\t%s\n' "$ts" "$alive" "$up" >> "$RL_DIR/engine_alive.tsv"
  code=$(curl -s -m 2 -o /dev/null -w '%{http_code}' "$BASE_URL$HEALTH_PATH" 2>/dev/null) || true
  root=$(curl -s -m 2 -o /dev/null -w '%{http_code}' "$BASE_URL/" 2>/dev/null) || true
  printf '%s\t%s\t%s\n' "$ts" "${code:-000}" "${root:-000}" >> "$RL_DIR/arc_alive_http.tsv"
}

delta_rl_load() {   # the load of the run, its wait and step R0; sets DELTA_RL_LOAD_START/END/RC and DELTA_RL_META
  local av=() w pid="" rc=0 nominal hard now r0_start="" t_r0 timed_out=0 cap0 tail_s n0=0 n1=0 last_alive=0 final_row=0 ms0 pad=0 real_end=""
  : > "$RL_DIR/engine_alive.tsv"; : > "$RL_DIR/arc_alive_http.tsv"
  delta_rl_tool argv "$DELTA_RL_LIST" "$RL_RID" > "$RL_DIR/argv.txt" || return 1
  while IFS= read -r w; do av+=("$w"); done < "$RL_DIR/argv.txt"
  cap0=$(delta_rl_h after.caps_s.R0); tail_s=$(delta_rl_h allow.gen_tail_s)
  [ ! -f "$JOB_DIR/run_dirs_runlist.txt" ] || n0=$(grep -c . "$JOB_DIR/run_dirs_runlist.txt")
  ms0=$(delta_rl_ms)
  DELTA_RL_LOAD_START=$(date +%s); DELTA_RL_LOAD_RC=0
  ! delta_rl_pad_on || pad=1
  case "$RL_LOAD" in
    session)     # the generator's whole output goes to gen_stdout.txt and is never echoed
      ( run_gen ${av[@]+"${av[@]}"} ) > "$RL_DIR/gen_stdout.txt" 2>&1 < /dev/null 6>&- 7>&- &
      pid=$! ;;
    synthetic)   # a prefill loop through the engine for duration_s; the vector is --duration-s D --tokens T --seed N
      ( "$DELTA_TOOL_PY" "$DELTA_TOOLS/probe_prefill.py" --base-url "$BASE_URL" --model "$SERVED_MODEL" --out "$RL_DIR/synthetic_load.json" \
            --run synthetic --when "$RL_RID" ${av[@]+"${av[@]}"} --warmup-n 0 --log-wait-s 0 ) > "$RL_DIR/gen_stdout.txt" 2>&1 < /dev/null 6>&- 7>&- &
      pid=$! ;;
  esac
  DELTA_RL_GEN_PID="$pid"
  nominal=$((DELTA_RL_LOAD_START + RL_DURATION + tail_s)); hard=$((nominal + cap0))
  t_r0=$(delta_rl_iso)
  if [ -n "$pid" ]; then
    # CONSTANT TIME: with the pad on, R0 lasts until its hard deadline (nominal + R0's cap, plus the allowance) whether the generator exited early,
    # at nominal or never; a generator still alive at the hard deadline is killed (rc 124)
    while :; do
      now=$(date +%s)
      if [ "$now" -ge "$hard" ]; then
        if kill -0 "$pid" 2>/dev/null; then timed_out=1; delta_rl_kill_tree "$pid"; fi
        break
      fi
      if ! kill -0 "$pid" 2>/dev/null; then
        [ -n "$real_end" ] || real_end=$now                       # when the generator was first seen gone: the SEALED ledger keeps it
        [ "$pad" = "1" ] || break
      fi
      if [ $((now - last_alive)) -ge 10 ] && [ "$now" -le "$nominal" ]; then delta_rl_alive_row; last_alive=$DELTA_RL_ALIVE_TS; fi      # every 10 s of the fixed window
      if [ "$now" -ge "$nominal" ]; then
        if [ "$final_row" = "0" ] && [ "$pad" = "1" ]; then delta_rl_alive_row; final_row=1; fi                        # one row at nominal
        if [ -z "$r0_start" ]; then r0_start=$now; t_r0=$(delta_rl_iso); fi
      fi
      sleep 0.5
    done
    wait "$pid" || rc=$?
    [ "$pad" = "0" ] || delta_rl_pad_until $(( ms0 + (RL_DURATION + tail_s + cap0) * 1000 + DELTA_RL_PAD_ALLOW_MS ))
  fi
  DELTA_RL_GEN_PID=""
  DELTA_RL_LOAD_END="${real_end:-$(date +%s)}"
  [ "$timed_out" = "0" ] || rc=124
  DELTA_RL_LOAD_RC=$rc
  # step R0: the generator has exited (it cancels its open requests when it stops); its exit status is the step's
  delta_rl_step_row R0 "$t_r0" "$(delta_rl_iso)" "$rc"
  DELTA_RL_META=""
  if [ "$RL_LOAD" = "session" ]; then
    [ ! -f "$JOB_DIR/run_dirs_runlist.txt" ] || n1=$(grep -c . "$JOB_DIR/run_dirs_runlist.txt")
    if [ "$n1" -gt "$n0" ]; then
      DELTA_RL_META=$(sed -n "${n1}p" "$JOB_DIR/run_dirs_runlist.txt" | sed 's#\\\\#/#g')
      echo "$DELTA_RL_META" > "$RL_DIR/generator_out_dir.txt"
    else
      # a fact about the generator after the load: a sealed note only (never the log, the closing line or a phase-1 file)
      echo "no_generator_dir: the generator wrote no output folder (no new line in run_dirs_runlist.txt)" >> "$RL_DIR/arc_notes.txt"
    fi
  fi
  return 0
}

delta_rl_epoch_iso() { date -u -d "@$1" +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || echo "$1"; }

delta_rl_run() {   # delta_rl_run ORDER RUN_ID LOAD CACHE DURATION SEED ARM NAME RUN_PLANNED_S FOLDER
  RL_ORDER="$1"; RL_RID="$2"; RL_LOAD="$3"; RL_CACHE="$4"; RL_DURATION="$5"; RL_SEED="$6"; RL_ARM="$7"; RL_NAME="$8"; local rplan="$9" folder="${10}" rc=0
  RL_DIR="$JOB_DIR/runs/$folder"; mkdir -p "$RL_DIR"; STAGE_DIR="$RL_DIR"
  : > "$RL_DIR/arc_steps.tsv"
  DELTA_RL_START_ATTEMPTS=0; DELTA_RL_START_S=""; DELTA_RL_POOL=""; DELTA_RL_POOL_DIFFERS=""; DELTA_RL_START_VERIFIED=""
  DELTA_RL_LOAD_START=""; DELTA_RL_LOAD_END=""; DELTA_RL_LOAD_RC=""; DELTA_RL_META=""; DELTA_RL_MEM_OBS=""
  RADIX=1; [ "$RL_CACHE" = "off" ] && RADIX=0; export RADIX
  DELTA_AFTER_START_S=$((rplan - $(delta_rl_h allow.start_s)))
  log "run $RL_RID (order $RL_ORDER): load=$RL_LOAD cache=$RL_CACHE duration=${RL_DURATION}s arm=$RL_ARM folder runs/$folder"
  # ---- 1. a fresh engine, one retry of a failed start
  delta_rl_start_engine || rc=$?
  if [ "$rc" -ne 0 ]; then
    DELTA_FAILED="$DELTA_FAILED run_${RL_RID}_start_failed"
    DELTA_RL_STOP="the engine of run $RL_RID could not be started (twice)"
    [ "$rc" -ne 2 ] || DELTA_RL_STOP="the engine of run $RL_RID could not be started and a GPU is still held"
    log "run $RL_RID: not started; the runs after it stay unstarted ($DELTA_RL_STOP)"
    delta_rl_record start_failed "" || true
    return 0
  fi
  # ---- 2. the fixed warm-up (before the flush), then idle, flush, canary: recorded, not acted on
  if ! delta_rl_capped 120 "$RL_DIR/warm_wrapper.out" delta_rl_warmup; then
    DELTA_FAILED="$DELTA_FAILED run_${RL_RID}_warmup"; log "run $RL_RID: the engine warm-up failed (recorded, the run goes on)"
  fi
  delta_idle_flush
  DELTA_RL_START_VERIFIED="$START_VERIFIED"
  # ---- 3. the marker: from here the run has begun
  # the node claim comes FIRST (design B.2 step 3, Part 2 A-9): a claim without a run only over-excludes this node, a run without its claim would let a later
  # job of the group use the node (rule N1). A claim that cannot be written means the run is not started: no marker, the engine goes down, the job stops
  if ! delta_rl_claim_node; then
    DELTA_FAILED="$DELTA_FAILED run_${RL_RID}_node_claim_failed"
    DELTA_RL_STOP="the node claim of run $RL_RID could not be written: the run is not started"
    log "run $RL_RID: $DELTA_RL_STOP"
    delta_engine_down > /dev/null 2>&1 || true; SERVER_PID=""
    delta_rl_record start_failed "" || true
    return 0
  fi
  rc=0; delta_rl_marker "$RL_RID" started || rc=$?
  if [ "$rc" -ne 0 ]; then delta_refuse "run $RL_RID already has a started marker in $DELTA_RL_STATE/$RL_RID: another job began it; it is not started again"; fi
  DELTA_RL_ACTIVE="$RL_RID"
  # ---- 4. the load (its output goes to gen_stdout.txt and is never echoed; the job log says only that it started and that it finished)
  log "run $RL_RID: load started"
  rc=0; delta_rl_load || rc=$?
  if [ "$rc" -ne 0 ]; then
    log "run $RL_RID: the load could not be built (runlist.py argv failed)"
    DELTA_RL_LOAD_RC=1; DELTA_RL_LOAD_END=$(date +%s); DELTA_FAILED="$DELTA_FAILED run_${RL_RID}_argv"
    delta_rl_step_row R0 "$(delta_rl_iso)" "$(delta_rl_iso)" 1      # the step table keeps its shape
  fi
  echo "run $RL_RID: load finished"      # no time stamp, no duration, no exit status: those are in run_ledger.tsv and arc_record.json (sealed)
  # ---- 5. the ledger line: run id, order, start, end, exit status, start and end as epoch seconds
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$RL_RID" "$RL_ORDER" "$(delta_rl_epoch_iso "${DELTA_RL_LOAD_START:-0}")" "$(delta_rl_epoch_iso "${DELTA_RL_LOAD_END:-0}")" \
      "${DELTA_RL_LOAD_RC:-}" "${DELTA_RL_LOAD_START:-}" "${DELTA_RL_LOAD_END:-}" >> "$JOB_DIR/run_ledger.tsv"
  # ---- the after-run check, identical after every run (R0 was written by the load step)
  delta_rl_arc_step R1 sleep "$GAP_S"
  delta_rl_arc_step R2 delta_rl_r2;  CANARY_N=$((CANARY_N + 1))      # the step's subshell used one canary number
  delta_rl_arc_step R3 delta_rl_r3
  delta_rl_arc_step R4 delta_rl_r4
  delta_rl_arc_step R5 delta_rl_r5;  SERVER_PID=""
  if delta_rl_gpus_held; then
    # a fact about the engine after the load (a hung engine after an overload arm is the likelier one to leave a GPU held): the job stops starting runs, which
    # shows through runs_done/runs_total; the reason is written to the sealed arc_notes.txt, never to the log or the closing line. No token of DELTA_FAILED
    # and no text of this branch (the log says only that no further run is started): the job still ends as failed, through FAILED_RUNS, which adds no word
    DELTA_RL_STOP="no further run is started"
    FAILED_RUNS=$((FAILED_RUNS + 1))
    echo "gpu_held: a process still held a GPU after the engine of run $RL_RID was stopped" >> "$RL_DIR/arc_notes.txt"
  fi
  delta_rl_arc_step R6 delta_rl_r6
  delta_rl_arc_step R7 delta_rl_r7
  if ! delta_rl_has_marker "$RL_RID" done; then delta_rl_record r7_failed "$RL_DIR/arc_steps.tsv" || true; fi
  DELTA_RL_ACTIVE=""
  if delta_rl_has_marker "$RL_RID" done; then DELTA_DONE="$DELTA_DONE run_$RL_RID"; echo "run $RL_RID: done"; fi      # no time stamp (it would date R2)
  return 0
}

delta_rl_time_gate() {   # delta_rl_time_gate RUN_ID RUN_PLANNED_S: 0 when the run's planned seconds plus the margin fit the wall time left
  local rem need; rem=$(remaining_seconds)
  need=$(( $2 + TIME_MARGIN_S ))
  if [ -z "$rem" ]; then      # the wall time left cannot be read (squeue gave nothing): a run that may not fit is not started
    delta_rl_marker "$1" skipped_time "needs ${need}s (planned $2s + margin ${TIME_MARGIN_S}s), the wall time left is unknown" || true
    DELTA_FAILED="$DELTA_FAILED run_${1}_skipped_time"
    DELTA_RL_STOP="the time gate: the wall time left cannot be read, run $1 is not started"
    log "run $1: $DELTA_RL_STOP; marker skipped_time, the job ends here"
    return 1
  fi
  [ "$need" -le "$rem" ] && return 0
  delta_rl_marker "$1" skipped_time "needs ${need}s (planned $2s + margin ${TIME_MARGIN_S}s), wall time left ${rem}s" || true
  DELTA_FAILED="$DELTA_FAILED run_${1}_skipped_time"
  DELTA_RL_STOP="the time gate: run $1 needs ${need}s, ${rem}s are left"
  log "run $1: $DELTA_RL_STOP; marker skipped_time, the job ends here"
  return 1
}

delta_rl_date_gate() {   # delta_rl_date_gate RUN_ID RUN_PLANNED_S: 0 when the run's PLANNED END (now + its planned seconds) is not after the list's last_date
  # (or last_date is null): the job refuses to start a run that would end after it (design E.5, R-LASTDATE). Applied only under pin strict; a record
  # pin writes the difference down (job_record.json, this log line) and goes on, as for every other check. The marker is skipped_date.
  local rc=0 out
  local nowopt=""      # a TEST tree may fix the clock (DELTA_RL_NOW, an ISO time with a zone); no other tree reads the variable
  if delta_rl_test_tree && [ -n "${DELTA_RL_NOW:-}" ]; then nowopt="--now $DELTA_RL_NOW"; fi
  out=$(delta_rl_tool last-date "$DELTA_RL_LIST" --planned-s "$2" $nowopt) || rc=$?
  [ "$rc" -ne 0 ] || return 0
  if [ "$(delta_rl_h pin)" != "strict" ]; then      # pin record: a difference is written down (job_record.json) and the job goes on, as for every other check
    log "run $1: $out; pin is '$(delta_rl_h pin)', so the run goes on"
    return 0
  fi
  delta_rl_marker "$1" skipped_date "$out" || true
  DELTA_FAILED="$DELTA_FAILED run_${1}_skipped_date"
  DELTA_RL_STOP="the list's last_date: $out (tool exit $rc), run $1 is not started"
  log "run $1: $DELTA_RL_STOP; marker skipped_date, the job ends here"
  return 1
}

mode_runlist() {
  local order rid load cache dur seed arm name rplan folder rs="${SLURM_RESTART_COUNT:-0}"
  case "$rs" in ''|*[!0-9]*) rs=0 ;; esac
  while IFS=$'\t' read -r order rid load cache dur seed arm name rplan folder <&9; do
    if [ -n "$DELTA_RL_STOP" ]; then log "run $rid: not started ($DELTA_RL_STOP)"; continue; fi
    if [ "$rs" -gt 0 ]; then   # a job that was run again: what is done or cut is not run again; a run that began and has neither is cut
      if delta_rl_has_marker "$rid" done || delta_rl_has_marker "$rid" cut; then log "run $rid: skipped (restart $rs: it carries a done or cut marker)"; continue; fi
      if delta_rl_has_marker "$rid" started; then
        delta_rl_marker "$rid" cut "inferred: began in an earlier job (restart $rs) that did not finish it" || true
        log "run $rid: began in an earlier job and has no done marker: marker cut (inferred), skipped"; continue
      fi
    fi
    delta_rl_date_gate "$rid" "$rplan" || continue
    delta_rl_time_gate "$rid" "$rplan" || continue
    delta_rl_run "$order" "$rid" "$load" "$cache" "$dur" "$seed" "$arm" "$name" "$rplan" "$folder"
  done 9< "$JOB_DIR/job_plan.tsv"
  log "mode runlist: $(delta_rl_counts); ${DELTA_RL_STOP:-no stop}"
  return 0
}
