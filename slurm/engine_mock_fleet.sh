#!/usr/bin/env bash
# Mock launcher of the FLEET job path (tests on a PC only; DELTA_ENGINE=mock). Sourced by slurm/fleet_common.sh after
# slurm/engine_mock_tp.sh; replaces launch_engine so that each engine gets its own mock server, its own log lines in the form of
# the real engine's pool lines, and its own settings from the per-engine lists MOCK_KV, MOCK_SLOTS and MOCK_PER_UNCACHED_TOKEN_S
# (blank-separated, one word per engine or one for all; FLEET_ENGINE_IDX selects the word). A KV_TOKENS that is a number caps the
# mock's pool as --max-total-tokens caps the real one. MOCK_FAIL_ENGINES (engine indices) makes those engines die at start (a test).
# RADIX=0: the stand-in cannot switch its cache off, but it puts the flag the real fleet launcher passes (--disable-radix-cache) on
# its command line (engine_cmd.txt, the launch line and the server log) and reports disable_radix_cache=True in its server_args line,
# where slurm/fleet_common.sh reads the real engine's. MOCK_LOG_RADIX_DISABLED (True|False; a test) makes that line report the given
# value whatever the flag (an engine that ignored the flag).

launch_engine() {
  local i="${FLEET_ENGINE_IDX:-0}" kv slots per extra="" rlog=False
  kv=$(fleet_word "${MOCK_KV:-20000}" "$i"); slots=$(fleet_word "${MOCK_SLOTS:-8}" "$i"); per=$(fleet_word "${MOCK_PER_UNCACHED_TOKEN_S:-0.000002}" "$i")
  case "$per" in *[eE]*) case "$per" in *.*) ;; *) die "MOCK_PER_UNCACHED_TOKEN_S '$per': write 0.000002 or 2.0e-6 (YAML reads 2e-6 as text)" ;; esac ;; esac
  case "${KV_TOKENS:-native}" in native|'') ;; *) [ "$KV_TOKENS" -lt "$kv" ] && kv="$KV_TOKENS" ;; esac
  if [ "${RADIX:-1}" = "0" ]; then extra=" --disable-radix-cache"; rlog=True; fi
  rlog="${MOCK_LOG_RADIX_DISABLED:-$rlog}"
  log "launching mock fleet engine $i on $FLEET_BIND_HOST:$PORT (gpu=$GPU_LIST kv=$kv slots=$slots per_uncached_token_s=$per) radix=${RADIX:-1} extra='$extra'"
  echo "--tp-size 1 --host $FLEET_BIND_HOST --port $PORT${KV_TOKENS:+ --max-total-tokens $KV_TOKENS}${MEM_FRACTION:+ --mem-fraction-static $MEM_FRACTION}$extra" > "$(dirname "$SERVER_LOG")/engine_cmd.txt"
  {
    echo "[2026-12-03 09:59:58] mock engine command line: $(cat "$(dirname "$SERVER_LOG")/engine_cmd.txt")"
    echo "[2026-12-03 09:59:59] server_args=ServerArgs(model_path='mock', tp_size=1, mem_fraction_static=${MEM_FRACTION:-0.67}, max_running_requests=256, disable_radix_cache=$rlog)"
    echo "[2026-12-03 10:00:00] Load weight end. type=Mock, avail mem=30.00 GB, mem usage=10.00 GB."
    echo "[2026-12-03 10:00:01] KV Cache is allocated. #tokens: $kv, K size: 1.00 GB, V size: 1.00 GB"
    echo "[2026-12-03 10:00:02] max_total_num_tokens=$kv, chunked_prefill_size=8192, max_running_requests=$slots, context_len=49152, available_gpu_mem=20.00 GB"
  } > "$SERVER_LOG"
  case " ${MOCK_FAIL_ENGINES:-} " in
    *" $i "*) ( echo "MOCK ENGINE $i: start-up failure (test)"; exit 1 ) >> "$SERVER_LOG" 2>&1 & SERVER_PID=$!; return 0 ;;
  esac
  PYTHONPATH="$REPO_DIR/src" "$ENV_GEN/bin/python" -m agentload.mock_server --port "$PORT" --set "host=$FLEET_BIND_HOST" \
      --set "kv_capacity_tokens=$kv" --set "slots=$slots" --set "per_uncached_token_s=$per" ${MOCK_EXTRA:-} >> "$SERVER_LOG" 2>&1 &
  SERVER_PID=$!
}
