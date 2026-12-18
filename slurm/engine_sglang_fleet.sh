#!/usr/bin/env bash
# SGLang launcher of the FLEET job path: ONE single-GPU engine (TP 1) per call. Sourced by slurm/fleet_common.sh AFTER
# slurm/delta_common.sh has sourced slurm/engine_sglang_tp.sh (whose check_engine_flags is kept as it is); only launch_engine is
# replaced, because the TP launcher binds 127.0.0.1. Here the bind host is FLEET_BIND_HOST (127.0.0.1 by default; 0.0.0.0 only for
# the UNPROVEN multi-node shape).
#
# Inputs (set by fleet_common.sh per engine before each call): GPU_LIST (one GPU index), PORT, SERVER_LOG, KV_TOKENS, MEM_FRACTION,
# and the job-wide MODEL, CONTEXT_LEN, POLICY, REFRESH, HF_REVISION, ENGINE_EXTRA_ARGS, ATTN_BACKEND, RADIX (the SUBMITTED value, which
# fleet_common.sh puts back after slurm/engine_sglang.sh has set its own; 0 = --disable-radix-cache).

launch_engine() {
  local extra="" help kv_flag="" mem_flag=""
  help=$(cat "$JOB_DIR/engine_help.txt" 2>/dev/null || true)
  [ "${KV_TOKENS:-native}" != "native" ] && kv_flag="--max-total-tokens $KV_TOKENS"
  [ -n "${MEM_FRACTION:-}" ] && mem_flag="$ENGINE_FLAG_MEMFRAC $MEM_FRACTION"
  if help_has_flag "$help" --sampling-defaults; then extra="$extra --sampling-defaults openai"; fi
  if [ "${RADIX:-1}" = "0" ]; then extra="$extra --disable-radix-cache"; fi
  if [ -n "${HICACHE_GB:-}" ]; then extra="$extra --enable-hierarchical-cache --hicache-size $HICACHE_GB"; fi
  if [ -n "${HF_REVISION:-}" ]; then extra="$extra --revision $HF_REVISION"; fi
  if [ "${ATTN_BACKEND:-flashinfer}" = "triton" ]; then extra="$extra --attention-backend triton --sampling-backend pytorch"; fi
  setup_jit_env
  unset CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH
  if declare -F delta_plain_compiler_env >/dev/null; then delta_plain_compiler_env; fi
  log "launching SGLang (fleet engine): gpu=$GPU_LIST host=$FLEET_BIND_HOST port=$PORT model=$MODEL policy=$POLICY refresh=$REFRESH kv_tokens=${KV_TOKENS:-native} mem_fraction=${MEM_FRACTION:-engine default} context=$CONTEXT_LEN radix=${RADIX:-1} extra='$extra' engine_extra_args='$ENGINE_EXTRA_ARGS'"
  set -f
  CUDA_VISIBLE_DEVICES="$GPU_LIST" CUDA_DEVICE_ORDER=PCI_BUS_ID \
  SGLANG_ENABLE_WAITING_PREFIX_REFRESH="$REFRESH" SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
  "$(engine_env_prefix)/bin/python" -m sglang.launch_server \
      --model-path "$MODEL" --host "$FLEET_BIND_HOST" --port "$PORT" \
      "$ENGINE_FLAG_TP" 1 \
      --schedule-policy "$POLICY" \
      --max-running-requests 256 --chunked-prefill-size 8192 $kv_flag $mem_flag \
      --context-length "$CONTEXT_LEN" \
      --enable-metrics --enable-cache-report $extra $ENGINE_EXTRA_ARGS \
      > "$SERVER_LOG" 2>&1 &
  SERVER_PID=$!
  set +f
  log "server pid $SERVER_PID, log $SERVER_LOG"
}
