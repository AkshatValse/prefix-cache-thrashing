#!/usr/bin/env bash
# SGLang launcher with tensor parallelism for the Delta job path. Sourced by slurm/delta_common.sh, never run alone.
#
# It sources slurm/engine_sglang.sh (whose bytes stay as they are) for the pieces that do not change (the JIT toolchain
# check, the environment variables of the engine) and replaces two functions: check_engine_flags and launch_engine.
#
# Flag names are never taken from memory: check_engine_flags runs "python -m sglang.launch_server --help" at job start,
# saves the whole text to $JOB_DIR/engine_help.txt, and refuses if a flag that the launch command uses is absent. The
# tensor-parallel flag name is the variable ENGINE_FLAG_TP (default --tp-size, the name the plan read in the documentation:
# NOT VERIFIED on the installed version until the first job reads it), the memory fraction flag is ENGINE_FLAG_MEMFRAC
# (default --mem-fraction-static, same status). Under TP the pool size that the engine prints is read into pool.txt by
# delta_write_pool (slurm/delta_common.sh).
#
# Inputs (set by delta_common.sh before this file is sourced): ENV_SGLANG, HF_HOME, MODEL, KV_TOKENS (a number or
# "native"), CONTEXT_LEN, POLICY, REFRESH, MEM_FRACTION (empty = the engine's own choice), TP and GPU_LIST (set per engine
# start), PORT, SERVER_LOG, JOB_DIR.

source "$REPO_DIR/slurm/engine_sglang.sh"

: "${ENGINE_FLAG_TP:=--tp-size}"
: "${ENGINE_FLAG_MEMFRAC:=--mem-fraction-static}"
: "${TP:=1}"
: "${GPU_LIST:=0}"
: "${ENGINE_EXTRA_ARGS:=}"   # words appended to the engine's command line after the other extras (a second model family's load options).
                            # They are separated by blanks, so a word CANNOT contain a blank; globbing is switched off around the two places
                            # that expand the variable (check_engine_flags, launch_engine), so a * or ? or [ in a word stays a plain character
                            # and never turns into the names of files in the current folder.
# RADIX (set per engine start by the caller; slurm/engine_sglang.sh sets 1 unless MODE=miss): 0 = the engine starts with its prefix cache
# disabled (--disable-radix-cache). ENGINE_NEEDS_NO_RADIX=1 (MODE=runlist, when a run of the job is cache-off) makes the flag check require
# that flag in the installed --help.

check_engine_flags() {
  local help py rc=0 f need
  py="$(engine_env_prefix)/bin/python"
  help=$("$py" -m sglang.launch_server --help 2>&1) || { echo "could not run sglang --help"; help=""; }
  printf '%s\n' "$help" > "$JOB_DIR/engine_help.txt"
  need="$ENGINE_FLAG_TP --schedule-policy --max-running-requests --chunked-prefill-size --context-length --enable-metrics --enable-cache-report --model-path --host --port"
  [ "${KV_TOKENS:-native}" = "native" ] || need="$need --max-total-tokens"
  [ "${ENGINE_NEEDS_NO_RADIX:-0}" != "1" ] || need="$need --disable-radix-cache"
  [ -z "${MEM_FRACTION:-}" ] || need="$need $ENGINE_FLAG_MEMFRAC"
  [ -z "${HF_REVISION:-}" ] || need="$need --revision"
  [ -z "${HICACHE_GB:-}" ] || need="$need --enable-hierarchical-cache --hicache-size"
  # every word of ENGINE_EXTRA_ARGS that starts with -- is a flag the engine must list (a --name=value word is checked by its name)
  set -f      # no globbing: a word of ENGINE_EXTRA_ARGS is taken as it is
  for f in $ENGINE_EXTRA_ARGS; do case "$f" in --*) need="$need ${f%%=*}" ;; esac; done
  set +f
  # shellcheck disable=SC2086
  check_flags "$help" $need || rc=1
  if ! help_has_flag "$help" "$ENGINE_FLAG_TP"; then
    echo "TP FLAG MISSING: the installed sglang's --help does not list $ENGINE_FLAG_TP (set ENGINE_FLAG_TP to the name it does list)."
    echo "lines of the help text that mention parallelism:"
    grep -n -i 'parallel\|--tp' <<< "$help" | head -20
    echo "the full help text is saved in $JOB_DIR/engine_help.txt"
  fi
  for f in --sampling-defaults; do
    if help_has_flag "$help" "$f"; then echo "optional flag ok:      $f"; else echo "optional flag missing: $f"; fi
  done
  "$py" -c "import sglang; print('sglang version:', sglang.__version__)" 2>&1 || true
  local pkgdir
  pkgdir=$("$py" -c "import sglang, os; print(os.path.dirname(sglang.__file__))" 2>/dev/null) || pkgdir=""
  check_envvars "$pkgdir" SGLANG_ENABLE_WAITING_PREFIX_REFRESH SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN || rc=1
  check_jit_toolchain || rc=1
  return "$rc"
}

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
  unset CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH   # (see delta_main) the module's CUDA 13.2 headers must not reach the kernel build
  if declare -F delta_plain_compiler_env >/dev/null; then delta_plain_compiler_env; fi   # setup_jit_env put the shim in front of the PATH; "cc" must not be the craype wrapper
  log "launching SGLang: tp=$TP gpus=$GPU_LIST model=$MODEL policy=$POLICY refresh=$REFRESH kv_tokens=${KV_TOKENS:-native} mem_fraction=${MEM_FRACTION:-engine default} context=$CONTEXT_LEN radix=${RADIX:-1} extra='$extra' engine_extra_args='$ENGINE_EXTRA_ARGS'"
  set -f      # no globbing in $ENGINE_EXTRA_ARGS (and in the other unquoted words of the command)
  CUDA_VISIBLE_DEVICES="$GPU_LIST" CUDA_DEVICE_ORDER=PCI_BUS_ID \
  SGLANG_ENABLE_WAITING_PREFIX_REFRESH="$REFRESH" SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
  "$(engine_env_prefix)/bin/python" -m sglang.launch_server \
      --model-path "$MODEL" --host 127.0.0.1 --port "$PORT" \
      "$ENGINE_FLAG_TP" "$TP" \
      --schedule-policy "$POLICY" \
      --max-running-requests 256 --chunked-prefill-size 8192 $kv_flag $mem_flag \
      --context-length "$CONTEXT_LEN" \
      --enable-metrics --enable-cache-report $extra $ENGINE_EXTRA_ARGS \
      > "$SERVER_LOG" 2>&1 &
  SERVER_PID=$!
  set +f
  log "server pid $SERVER_PID, log $SERVER_LOG"
}
