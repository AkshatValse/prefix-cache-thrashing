#!/usr/bin/env bash
# Mock engine for the Delta job path (tests on a PC only; selected with DELTA_ENGINE=mock, which the banner prints).
# It stands in for slurm/engine_sglang_tp.sh: the same function names, the mock server of src/agentload/mock_server.py behind
# them, and a few lines in the server log in the form of the real engine's pool lines so that pool.txt can be tested.
ENGINE=mock
HEALTH_PATH=/health
FLUSH_PATH=/flush_cache
FLUSH_METHOD=POST
RADIX=1      # 0 = "prefix cache off": the stand-in cannot switch its cache off, but it puts the flag the real launcher passes
             # (--disable-radix-cache) on its command line, which it prints into the server log and into engine_cmd.txt
SERVED_MODEL=mock
MODEL=mock
: "${ENGINE_FLAG_TP:=--tp-size}"
: "${TP:=1}"
: "${GPU_LIST:=0}"

engine_required_vars() { :; }
engine_env_dir() { echo "$ENV_SGLANG"; }   # record_environment writes pip_freeze_<name>.txt for it (MODE=runlist records the environment also here)
engine_env_prefix() { echo "$ENV_SGLANG"; }

check_engine_flags() {
  printf '%s\n' "${DELTA_MOCK_HELP:---tp-size --schedule-policy --model-path --port --disable-radix-cache}" > "$JOB_DIR/engine_help.txt"
  local help rc=0 need="$ENGINE_FLAG_TP"
  help=$(cat "$JOB_DIR/engine_help.txt")
  [ "${ENGINE_NEEDS_NO_RADIX:-0}" != "1" ] || need="$need --disable-radix-cache"
  check_flags "$help" $need || rc=1
  # what the real check prints after its flags. The stand-in does NOT claim to be the engine: its default line is not the registered one, so a
  # strict list refuses a job that was started on the mock by mistake; a test that wants the registered line says so (DELTA_MOCK_VERSION_LINE)
  echo "${DELTA_MOCK_VERSION_LINE:-sglang version: MOCK stand-in engine (not an engine)}"
  if [ "$rc" -ne 0 ]; then echo "TP FLAG MISSING: $ENGINE_FLAG_TP; the full help text is saved in $JOB_DIR/engine_help.txt"; fi
  return "$rc"
}

launch_engine() {
  local cmdline="--tp-size $TP"
  [ "${RADIX:-1}" != "0" ] || cmdline="$cmdline --disable-radix-cache"
  log "launching mock server on port $PORT (tp=$TP gpus=$GPU_LIST radix=${RADIX:-1})"
  echo "$cmdline" > "$(dirname "$SERVER_LOG")/engine_cmd.txt"
  {
    echo "[2026-11-14 09:59:58] mock engine command line: $cmdline"
    echo "[2026-11-14 09:59:59] server_args=ServerArgs(model_path='mock', tp_size=$TP, mem_fraction_static=0.88, max_running_requests=256)"
    echo "[2026-11-14 10:00:00 TP0] Load weight end. type=Mock, avail mem=30.00 GB, mem usage=10.00 GB."
    echo "[2026-11-14 10:00:01 TP0] KV Cache is allocated. #tokens: ${MOCK_KV:-20000}, K size: 1.00 GB, V size: 1.00 GB"
    echo "[2026-11-14 10:00:02 TP0] max_total_num_tokens=${MOCK_KV:-20000}, chunked_prefill_size=8192, max_running_requests=${MOCK_SLOTS:-8}, context_len=49152, available_gpu_mem=20.00 GB"
  } > "$SERVER_LOG"
  if [ -n "${DELTA_MOCK_HANG:-}" ]; then   # alive but never healthy: an engine stuck in start-up (a test of the start-up limit)
    sleep 100000 >> "$SERVER_LOG" 2>&1 &
    SERVER_PID=$!
    return 0
  fi
  PYTHONPATH="$REPO_DIR/src" "$ENV_GEN/bin/python" -m agentload.mock_server --port "$PORT" \
      --set "kv_capacity_tokens=${MOCK_KV:-20000}" --set "slots=${MOCK_SLOTS:-8}" ${MOCK_EXTRA:-} >> "$SERVER_LOG" 2>&1 &
  SERVER_PID=$!
}
