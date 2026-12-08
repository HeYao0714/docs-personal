#!/usr/bin/env bash
#
# Single-node 8-card Kimi-K3 launcher for Ascend NPU.
#
# Derived from run_64p_4node_dcp_dspark_cluster.sh, with these changes:
#   * single node (NNODES=1), default TP=8 across the 8 local NPU cards.
#     DP-attention and DCP are optional and off by default (DP_SIZE=1, DCP_SIZE=1);
#     raise them via env to add data-parallel attention / decode context parallel.
#   * target transformer is truncated to NUM_LAYERS (default 37). SGLang has no
#     CLI layer-count flag, so this script builds a derived model directory that
#     symlinks the original weights/tokenizer and only rewrites config.json's
#     num_hidden_layers (and layer_types) to NUM_LAYERS.
#   * DSPARK speculative decoding is disabled (no draft model, less memory).
#   * cluster orchestration (ssh/docker/_node) removed; runs on the local host.
#
# Examples:
#   ./run_8card_kimi_k3_37layers.sh config                 # print the command only
#   ./run_8card_kimi_k3_37layers.sh start                  # launch in the foreground
#   ./run_8card_kimi_k3_37layers.sh start-bg               # launch in the background
#   ./run_8card_kimi_k3_37layers.sh status
#   ./run_8card_kimi_k3_37layers.sh stop
#
# Useful env overrides:
#   MODEL_PATH=...      NUM_LAYERS=37     TP_SIZE=8     DP_SIZE=1     DCP_SIZE=1
#   MEM_FRACTION_STATIC=0.70              MAX_TOTAL_TOKENS=8192
#   MAX_RUNNING_REQUESTS=16               CHUNKED_PREFILL_SIZE=4096
#   MOE_A2A_BACKEND=none                  NET_IFACE=lo
#
# WARNING: truncating layers does not shrink the MoE expert weights. If weight
# loading OOMs, lower NUM_LAYERS further or raise DCP_SIZE / lower
# MEM_FRACTION_STATIC.

set -euo pipefail

SCRIPT_NAME="$(basename "${BASH_SOURCE[0]}")"
SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
    cat >&2 <<EOF
Usage: $0 {start|start-bg|status|stop|config}

Single-node 8-card Kimi-K3 on Ascend NPU, target truncated to NUM_LAYERS.

Topology env:
  TP_SIZE=8            tensor-parallel size (<= local NPU count)
  DP_SIZE=1            attention data-parallel size (TP_SIZE %% DP_SIZE == 0)
  DCP_SIZE=1           decode context parallel size
                       (attn_tp = TP_SIZE / DP_SIZE, attn_tp %% DCP_SIZE == 0;
                        DCP_SIZE>1 requires ASCEND_USE_FIA=1)
EOF
}

is_positive_integer() {
    [[ "$1" =~ ^[1-9][0-9]*$ ]]
}

# ---------------------------------------------------------------------------
# Knobs
# ---------------------------------------------------------------------------
PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_PATH="${MODEL_PATH:-/home/weights/Kimi-K3-w4a8-int-moe}"
TOKENIZER_PATH="${TOKENIZER_PATH:-${MODEL_PATH}}"
NUM_LAYERS="${NUM_LAYERS:-37}"

NNODES=1
TP_SIZE="${TP_SIZE:-8}"
DP_SIZE="${DP_SIZE:-1}"
DCP_SIZE="${DCP_SIZE:-1}"
# ASCEND_RT_VISIBLE_DEVICES defaults to the first TP_SIZE cards (0..TP-1).
ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-15010}"
DIST_PORT="${DIST_PORT:-30143}"

MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.70}"
MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-8192}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-16}"
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-4096}"
MAX_MAMBA_CACHE_SIZE="${MAX_MAMBA_CACHE_SIZE-}"
PAGE_SIZE="${PAGE_SIZE-}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE-}"
MOE_A2A_BACKEND="${MOE_A2A_BACKEND:-none}"
EP_SIZE="${EP_SIZE-}"
DISABLE_CUDA_GRAPH="${DISABLE_CUDA_GRAPH:-1}"
ENABLE_PREFIX_CACHE="${ENABLE_PREFIX_CACHE:-0}"
ENABLE_METRICS="${ENABLE_METRICS:-0}"
ENABLE_SHARED_EXPERTS_ATTN_TP="${ENABLE_SHARED_EXPERTS_ATTN_TP:-1}"
ENABLE_DENSE_MLP_ATTN_TP="${ENABLE_DENSE_MLP_ATTN_TP:-1}"
DCP_COMM_BACKEND="${DCP_COMM_BACKEND:-a2a}"
ASCEND_USE_FIA="${ASCEND_USE_FIA:-}"
NET_IFACE="${NET_IFACE:-lo}"

# Optional SGLang source tree / kernel tree. Leave empty to use whatever is
# installed in the container.
SGLANG_SOURCE_ROOT="${SGLANG_SOURCE_ROOT:-}"
KERNEL_CODE_ROOT="${KERNEL_CODE_ROOT:-/home/q00886407/K3-DCP/sgl-kernel-npu-community-base}"
KERNEL_PYTHON_ROOT="${KERNEL_CODE_ROOT}/python/sgl_kernel_npu"

run_tag="kimi_k3_1node_tp${TP_SIZE}_dp${DP_SIZE}_dcp${DCP_SIZE}_${NUM_LAYERS}layers"
LAYER_DIR="${LAYER_DIR:-${SCRIPT_ROOT}/derived/kimi_k3_${NUM_LAYERS}layers}"
LOG_DIR="${LOG_DIR:-${SCRIPT_ROOT}/logs/${run_tag}}"
PID_FILE="${LOG_DIR}/server.pid"

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
for value in "${NUM_LAYERS}" "${TP_SIZE}" "${DP_SIZE}" "${DCP_SIZE}" \
             "${MAX_TOTAL_TOKENS}" "${MAX_RUNNING_REQUESTS}" "${CHUNKED_PREFILL_SIZE}"; do
    if ! is_positive_integer "${value}"; then
        echo "NUM_LAYERS / TP_SIZE / DP_SIZE / DCP_SIZE / MAX_TOTAL_TOKENS / MAX_RUNNING_REQUESTS / CHUNKED_PREFILL_SIZE must be positive integers (got '${value}')." >&2
        exit 2
    fi
done
if [[ -n "${PAGE_SIZE}" ]] && ! is_positive_integer "${PAGE_SIZE}"; then
    echo "PAGE_SIZE must be empty or a positive integer." >&2
    exit 2
fi
if [[ -n "${MAX_MAMBA_CACHE_SIZE}" ]] && ! is_positive_integer "${MAX_MAMBA_CACHE_SIZE}"; then
    echo "MAX_MAMBA_CACHE_SIZE must be empty or a positive integer." >&2
    exit 2
fi
if [[ -n "${EP_SIZE}" ]] && ! is_positive_integer "${EP_SIZE}"; then
    echo "EP_SIZE must be empty or a positive integer." >&2
    exit 2
fi
if (( TP_SIZE % DP_SIZE != 0 )); then
    echo "TP_SIZE (${TP_SIZE}) must be divisible by DP_SIZE (${DP_SIZE})." >&2
    exit 2
fi
attn_tp_size=$(( TP_SIZE / DP_SIZE ))
if (( attn_tp_size % DCP_SIZE != 0 )); then
    echo "attention-TP (${attn_tp_size}) must be divisible by DCP_SIZE (${DCP_SIZE})." >&2
    exit 2
fi
# DCP on NPU needs FIA. Default it on when DCP>1; validate an explicit value.
if (( DCP_SIZE > 1 )); then
    if [[ -z "${ASCEND_USE_FIA}" ]]; then
        ASCEND_USE_FIA=1
    fi
    case "${ASCEND_USE_FIA}" in
        1|true|True|TRUE) ;;
        *) echo "Kimi-K3 NPU DCP_SIZE>1 requires ASCEND_USE_FIA=1 (got '${ASCEND_USE_FIA}')." >&2; exit 2 ;;
    esac
fi
if [[ "${MOE_A2A_BACKEND}" != "none" && -z "${EP_SIZE}" ]]; then
    echo "NOTE: MOE_A2A_BACKEND=${MOE_A2A_BACKEND} set without EP_SIZE; defaulting EP_SIZE=${TP_SIZE}." >&2
    EP_SIZE="${TP_SIZE}"
fi
if [[ "${MOE_A2A_BACKEND}" != "none" && "${MOE_A2A_BACKEND}" != "deepep" ]]; then
    echo "MOE_A2A_BACKEND must be 'none' or 'deepep' (got '${MOE_A2A_BACKEND}')." >&2
    exit 2
fi
for flag in DISABLE_CUDA_GRAPH ENABLE_PREFIX_CACHE ENABLE_METRICS; do
    case "${!flag}" in 0|1) ;; *) echo "${flag} must be 0 or 1." >&2; exit 2 ;; esac
done
if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
    echo "Invalid MODEL_PATH; config.json not found: ${MODEL_PATH}" >&2
    exit 2
fi
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    echo "PYTHON_BIN '${PYTHON_BIN}' not found; it is required to rewrite config.json." >&2
    exit 2
fi

# ---------------------------------------------------------------------------
# Derived NUM_LAYERS-layer model (symlink weights, rewrite config.json)
# ---------------------------------------------------------------------------
prepare_layer_reduced_model() {
    if [[ -f "${LAYER_DIR}/config.json" ]]; then
        local current=""
        current="$("${PYTHON_BIN}" -c "
import json
cfg = json.load(open('${LAYER_DIR}/config.json'))
def pick(obj):
    if isinstance(obj, dict):
        for k in ('text_config', 'language_config', 'llm_config', 'decoder', 'transformer'):
            if isinstance(obj.get(k), dict) and isinstance(obj[k].get('num_hidden_layers'), int):
                return obj[k]['num_hidden_layers']
        if isinstance(obj.get('num_hidden_layers'), int):
            return obj['num_hidden_layers']
    return -1
print(pick(cfg))
" 2>/dev/null)" || current=""
        if [[ "${current}" == "${NUM_LAYERS}" ]]; then
            echo "Derived ${NUM_LAYERS}-layer model already present: ${LAYER_DIR}"
            return 0
        fi
        echo "Refreshing derived model at ${LAYER_DIR} (was ${current:-unknown} layers)."
        rm -rf "${LAYER_DIR}"
    fi

    mkdir -p "${LAYER_DIR}"
    local entry base
    for entry in "${MODEL_PATH}"/*; do
        base="$(basename "${entry}")"
        [[ "${base}" == "config.json" ]] && continue
        ln -sfn "${entry}" "${LAYER_DIR}/${base}"
    done

    "${PYTHON_BIN}" - "${MODEL_PATH}/config.json" "${LAYER_DIR}/config.json" "${NUM_LAYERS}" <<'PY'
import json
import os
import sys

src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
with open(src) as handle:
    cfg = json.load(handle)

targets = []


def collect(obj, path):
    if not isinstance(obj, dict):
        return
    if isinstance(obj.get("num_hidden_layers"), int):
        targets.append((obj, path or "<root>"))
    for key in ("text_config", "language_config", "llm_config", "decoder", "transformer"):
        if isinstance(obj.get(key), dict):
            collect(obj[key], f"{path}.{key}" if path else key)


collect(cfg, "")
if not targets:
    sys.exit("num_hidden_layers not found in config.json; cannot truncate layers")

# Prefer a language/text sub-config over the root when both carry the field.
sub = [item for item in targets if item[1] != "<root>"]
chosen = sub if sub else targets

for obj, path in chosen:
    original = obj["num_hidden_layers"]
    if original <= n:
        sys.exit(
            f"requested NUM_LAYERS={n} is >= checkpoint layers ({original}) at {path}; "
            "nothing to truncate"
        )
    obj["num_hidden_layers"] = n
    layer_types = obj.get("layer_types")
    if isinstance(layer_types, list) and len(layer_types) > n:
        obj["layer_types"] = layer_types[:n]
    print(f"config: num_hidden_layers {original} -> {n} at {path}")

os.makedirs(os.path.dirname(dst), exist_ok=True)
with open(dst, "w") as handle:
    json.dump(cfg, handle, indent=2, ensure_ascii=False)
PY

    echo "Derived ${NUM_LAYERS}-layer model written to ${LAYER_DIR}"
}

# ---------------------------------------------------------------------------
# Environment + server command
# ---------------------------------------------------------------------------
build_server_args() {
    local -a args=(
        --model-loader-extra-config '{"enable_multithread_load": true}'
        --dist-init-addr "127.0.0.1:${DIST_PORT}"
        --nnodes "${NNODES}"
        --node-rank 0
        --model-path "${LAYER_DIR}"
        --tokenizer-path "${TOKENIZER_PATH}"
        --trust-remote-code
        --attention-backend ascend
        --device npu
        --quantization modelslim
        --dtype bfloat16
        --tp-size "${TP_SIZE}"
    )
    if (( DP_SIZE > 1 )); then
        args+=(--enable-dp-attention --dp-size "${DP_SIZE}" --enable-dp-lm-head)
    fi
    if (( TP_SIZE > 1 )) && [[ "${ENABLE_SHARED_EXPERTS_ATTN_TP}" == "1" ]]; then
        args+=(--enable-shared-experts-attn-tp)
    fi
    if (( TP_SIZE > 1 )) && [[ "${ENABLE_DENSE_MLP_ATTN_TP}" == "1" ]]; then
        args+=(--enable-dense-mlp-attn-tp)
    fi
    args+=(--dcp-size "${DCP_SIZE}")
    if (( DCP_SIZE > 1 )); then
        args+=(--dcp-comm-backend "${DCP_COMM_BACKEND}")
    fi
    [[ -n "${PAGE_SIZE}" ]] && args+=(--page-size "${PAGE_SIZE}")
    [[ -n "${KV_CACHE_DTYPE}" ]] && args+=(--kv-cache-dtype "${KV_CACHE_DTYPE}")
    args+=(
        --mem-fraction-static "${MEM_FRACTION_STATIC}"
        --chunked-prefill-size "${CHUNKED_PREFILL_SIZE}"
        --max-total-tokens "${MAX_TOTAL_TOKENS}"
        --max-running-requests "${MAX_RUNNING_REQUESTS}"
    )
    [[ -n "${MAX_MAMBA_CACHE_SIZE}" ]] && args+=(--max-mamba-cache-size "${MAX_MAMBA_CACHE_SIZE}")
    args+=(--reasoning-parser kimi_k3 --moe-a2a-backend "${MOE_A2A_BACKEND}")
    [[ -n "${EP_SIZE}" ]] && args+=(--ep-size "${EP_SIZE}")
    [[ "${ENABLE_PREFIX_CACHE}" == "0" ]] && args+=(--disable-radix-cache)
    [[ "${DISABLE_CUDA_GRAPH}" == "1" ]] && args+=(--disable-cuda-graph)
    [[ "${ENABLE_METRICS}" == "1" ]] && args+=(--enable-metrics)
    args+=(--watchdog-timeout 9000 --host "${HOST}" --port "${PORT}")
    printf '%s\n' "${args[@]}"
}

setup_environment() {
    local env_script
    for env_script in \
        /usr/local/Ascend/ascend-toolkit/set_env.sh \
        /usr/local/Ascend/nnal/atb/set_env.sh; do
        if [[ -f "${env_script}" ]]; then
            set +u
            # shellcheck disable=SC1090
            source "${env_script}"
            set -u
        fi
    done

    if [[ -z "${ASCEND_RT_VISIBLE_DEVICES}" ]]; then
        ASCEND_RT_VISIBLE_DEVICES="$(seq -s, 0 $(( TP_SIZE - 1 )))"
    fi
    export ASCEND_RT_VISIBLE_DEVICES
    if (( DCP_SIZE > 1 )); then
        export ASCEND_USE_FIA="${ASCEND_USE_FIA}"
    fi
    export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
    export STREAMS_PER_DEVICE="${STREAMS_PER_DEVICE:-32}"
    export SGLANG_SET_CPU_AFFINITY="${SGLANG_SET_CPU_AFFINITY:-1}"
    export HCCL_SOCKET_IFNAME="${NET_IFACE}"
    export GLOO_SOCKET_IFNAME="${NET_IFACE}"
    export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"

    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
    unset SGLANG_ENABLE_SPEC_V2
    unset SGLANG_ENABLE_CP_V2

    local -a python_paths=()
    [[ -n "${SGLANG_SOURCE_ROOT}" ]] && python_paths+=("${SGLANG_SOURCE_ROOT}/python")
    [[ -d "${KERNEL_PYTHON_ROOT}" ]] && python_paths+=("${KERNEL_PYTHON_ROOT}")
    if (( ${#python_paths[@]} > 0 )); then
        local joined
        joined="$(IFS=:; echo "${python_paths[*]}")"
        export PYTHONPATH="${joined}${PYTHONPATH:+:${PYTHONPATH}}"
    fi

    if [[ -d "${KERNEL_PYTHON_ROOT}" ]]; then
        if [[ ! -f "${KERNEL_PYTHON_ROOT}/activation/situ.py" || \
              ! -f "${KERNEL_PYTHON_ROOT}/lib/libsgl_kernel_npu.so" ]]; then
            echo "WARNING: KERNEL_CODE_ROOT looks incomplete (missing situ.py or libsgl_kernel_npu.so): ${KERNEL_PYTHON_ROOT}" >&2
            echo "         Kimi-K3 ModelSlim MoE needs a recent sgl_kernel_npu; continuing anyway." >&2
        fi
    else
        echo "NOTE: KERNEL_CODE_ROOT not found (${KERNEL_CODE_ROOT}); relying on the installed sgl_kernel_npu." >&2
    fi
}

print_summary() {
    echo "Kimi-K3 single-node 8-card NPU launch:"
    echo "  model=${MODEL_PATH} -> derived=${LAYER_DIR} (${NUM_LAYERS} layers)"
    echo "  devices=${ASCEND_RT_VISIBLE_DEVICES}, TP=${TP_SIZE}, DP=${DP_SIZE}, attn-TP=${attn_tp_size}, DCP=${DCP_SIZE}, MoE-a2a=${MOE_A2A_BACKEND}${EP_SIZE:+, EP=${EP_SIZE}}, spec=disabled"
    echo "  mem-fraction-static=${MEM_FRACTION_STATIC}, max-total-tokens=${MAX_TOTAL_TOKENS}, max-running-requests=${MAX_RUNNING_REQUESTS}, chunked-prefill=${CHUNKED_PREFILL_SIZE}"
    echo "  prefix-cache=${ENABLE_PREFIX_CACHE}, graph=$([[ "${DISABLE_CUDA_GRAPH}" == "1" ]] && echo disabled || echo enabled), metrics=${ENABLE_METRICS}, FIA=${ASCEND_USE_FIA:-inherited}"
    echo "  service=${HOST}:${PORT}, dist=127.0.0.1:${DIST_PORT}, iface=${NET_IFACE}, log-dir=${LOG_DIR}"
}

# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------
ACTION="${1:-start}"
CONFIG_ONLY=0
case "${ACTION}" in
    start|start-bg|status|stop) ;;
    config) CONFIG_ONLY=1 ;;
    *) usage; exit 2 ;;
esac

if [[ "${ACTION}" == "status" ]]; then
    if [[ -f "${PID_FILE}" ]] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
        echo "RUNNING pid=$(cat "${PID_FILE}")"
    else
        echo "STOPPED"
    fi
    exit 0
fi

if [[ "${ACTION}" == "stop" ]]; then
    if [[ -f "${PID_FILE}" ]]; then
        pid="$(cat "${PID_FILE}")"
        kill -TERM "${pid}" 2>/dev/null || true
        for _ in {1..20}; do
            kill -0 "${pid}" 2>/dev/null || break
            sleep 0.5
        done
        kill -KILL "${pid}" 2>/dev/null || true
        rm -f "${PID_FILE}"
        echo "STOPPED"
    else
        echo "No pid file; nothing to stop."
    fi
    exit 0
fi

prepare_layer_reduced_model
setup_environment
mkdir -p "${LOG_DIR}"

mapfile -t SERVER_ARGS < <(build_server_args)
print_summary

if [[ "${CONFIG_ONLY}" == "1" ]]; then
    printf '  command:'
    printf ' %q' "${PYTHON_BIN}" -m sglang.launch_server "${SERVER_ARGS[@]}"
    printf '\n'
    exit 0
fi

if [[ "${ACTION}" == "start-bg" ]]; then
    log_file="${LOG_DIR}/server_$(date '+%Y-%m-%d_%H-%M-%S').log"
    nohup setsid "${PYTHON_BIN}" -m sglang.launch_server "${SERVER_ARGS[@]}" \
        >"${log_file}" 2>&1 </dev/null &
    echo $! >"${PID_FILE}"
    echo "Started pid=$(cat "${PID_FILE}"); log=${log_file}"
    exit 0
fi

log_file="${LOG_DIR}/server_$(date '+%Y-%m-%d_%H-%M-%S').log"
echo "Launching (foreground); log=${log_file}"
set +e
"${PYTHON_BIN}" -m sglang.launch_server "${SERVER_ARGS[@]}" 2>&1 | tee "${log_file}"
exit "${PIPESTATUS[0]}"
