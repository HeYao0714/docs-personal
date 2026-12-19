#!/usr/bin/env bash
# GLM-5.3-Flash | P40 / D256 | 2 × 8 NPU
# 两端各运行一个角色，待 P、D 就绪后在 P 端另开终端启动 router。
# bash launch_pd.sh prefill
# bash launch_pd.sh decode
# bash launch_pd.sh router
# 第二个参数 --dry-run 只打印命令。日志输出到当前终端。
set +x
set -eo pipefail
umask 077

# 按环境修改这里，或在启动前 export 同名变量。地址必须是对端可达的本机 IP。
P_HOST=${P_HOST:-192.168.45.96}
D_HOST=${D_HOST:-192.168.45.97}
P_PORT=${P_PORT:-18824}
D_PORT=${D_PORT:-18825}
R_PORT=${R_PORT:-8001}
MODEL=${MODEL:-/home/weight/GLM-5.3-Flash-w8a8-mxfp8}
# 已安装对应版本时，以下两个路径可留空。SGLANG_REPO 指向包含 python/ 的仓库根目录。
SGLANG_REPO=${SGLANG_REPO:-}
FLASHKDA_PYTHON=${FLASHKDA_PYTHON:-}
# 管理密钥从现有环境变量 SGLANG_ADMIN_API_KEY 或外部 ADMIN_KEY_FILE 读取。
ADMIN_KEY_FILE=${ADMIN_KEY_FILE:-}
# P 端需预装包含 MHC 推理优化的 sgl-kernel-npu，专家映射放在本脚本旁边。
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)

role=${1:-}
if [[ $# -gt 2 || ( $# -eq 2 && $2 != --dry-run ) ]]; then
    echo "用法 bash $0 {prefill|decode|router} [--dry-run]" >&2
    exit 2
fi
run() {
    if [[ $dry == 1 ]]; then
        printf '%q ' "$@"
        printf '\n'
        exit 0
    fi
    exec "$@"
}
dry=0
if [[ ${2:-} == --dry-run ]]; then dry=1; fi
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export no_proxy="127.0.0.1,localhost,$P_HOST,$D_HOST" NO_PROXY="127.0.0.1,localhost,$P_HOST,$D_HOST"
case "$role" in
    router)
        unset SGLANG_ADMIN_API_KEY OPENAI_API_KEY API_KEY
        run sgl-router --model-id GLM-5.3-Flash --no-tokenizer \
            --worker-urls "http://$P_HOST:$P_PORT" "http://$D_HOST:$D_PORT" \
            --host "$P_HOST" --port "$R_PORT" --chat-routing legacy --policy round_robin --request-timeout-secs 600
        ;;
    prefill|decode) ;;
    *) echo "用法 bash $0 {prefill|decode|router} [--dry-run]" >&2; exit 2 ;;
esac

# 只重置本次实测涉及的实验开关，保留调用者已有的 Python 搜索路径。
unset SGLANG_ASCEND_FLASH_KDA SGLANG_ASCEND_FLASH_KDA_REUSE_SLOTS SGLANG_NPU_GLM53_ZS
unset SGLANG_NPU_PD_POLL_SHM SGLANG_NPU_KPOOL_CP_SCRATCH SGLANG_NPU_KPOOL_FAST_PLAN
unset SGLANG_CP_INTERLEAVE_BLOCK_SIZE SGLANG_NPU_HYBRID_TAIL_TOKENS SGLANG_NPU_GLM53_KDA_MXFP8_MODULES
unset SGLANG_ENABLE_SPEC_V2 SGLANG_SPEC_ENABLE_OVERLAP_REFLOW SGLANG_NPU_USE_MULTI_STREAM
unset SGLANG_DECODE_STATE_FREE_RADIX SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS
unset SGLANG_DISAGG_STAGING_BUFFER SGLANG_NPU_MEGA_MOE_FAST_PREP SGLANG_NPU_CP64_DSA_ONLY
unset MHC1210_TEST SGLANG_LOG_MAMBA_PREFIX_MATCH MOONCAKE_PROTOCOL MC_FORCE_TCP
unset SGLANG_IS_IN_CI ENABLE_PROFILING FLASH_KDA_ARCH SGLANG_OPT_GLM53_KDA_PTPC_MODULES
export PYTHONDONTWRITEBYTECODE=1
if [[ $dry == 0 ]]; then
    [[ -r "$MODEL/config.json" ]] || { echo "请检查 MODEL 路径" >&2; exit 1; }
    if [[ -z ${SGLANG_ADMIN_API_KEY:-} && -n $ADMIN_KEY_FILE ]]; then
        SGLANG_ADMIN_API_KEY=$(cat "$ADMIN_KEY_FILE")
    fi
    : "${SGLANG_ADMIN_API_KEY:?请设置 SGLANG_ADMIN_API_KEY 或 ADMIN_KEY_FILE}"
    export SGLANG_ADMIN_API_KEY
    cann_env=${CANN_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}
    if [[ -r $cann_env ]]; then source "$cann_env"; fi
    for vendor in customize custom_transformer; do
        v="${ASCEND_OPP_PATH:-}/vendors/$vendor/bin/set_env.bash"
        if [[ -r $v ]]; then source "$v"; fi
    done
    if [[ -n $SGLANG_REPO ]]; then
        [[ -d "$SGLANG_REPO/python/sglang" ]] || { echo "请检查 SGLANG_REPO" >&2; exit 1; }
        export PYTHONPATH="$SGLANG_REPO/python${PYTHONPATH:+:$PYTHONPATH}"
    fi
fi
export HCCL_OP_EXPANSION_MODE=CCU_SCHED SGLANG_NPU_GLM53_ZS_REPORT=1
moe_cfg='{"prefill":"allgather","decode":"low_latency"}'

main() {
    case "$role" in
    prefill)
        host=$P_HOST; port=$P_PORT
        chunk=40960; max_running=40; mem_frac=0.68
        attn_dp=1; steps=4; draft_tokens=5
        if [[ $dry == 0 ]]; then
            if [[ -n $FLASHKDA_PYTHON ]]; then
                export PYTHONPATH="$FLASHKDA_PYTHON${PYTHONPATH:+:$PYTHONPATH}"
            fi
            [[ -r "$SCRIPT_DIR/balanced_r16.json" ]] || { echo "请将 balanced_r16.json 放在脚本旁边" >&2; exit 1; }
            python3 -c 'from attention.flash_kda.torch_extension import flash_kda, flash_kda_fwd, flash_kda_metadata'
        fi
        export SGLANG_CP_INTERLEAVE_BLOCK_SIZE=64 SGLANG_NPU_HYBRID_TAIL_TOKENS=13312
        export SGLANG_NPU_KPOOL_FAST_PLAN=1 SGLANG_NPU_GLM53_ZS=1 SGLANG_NPU_KPOOL_CP_SCRATCH=1
        export SGLANG_ASCEND_FLASH_KDA_REUSE_SLOTS=1
        export SGLANG_ASCEND_FLASH_KDA=1
        graph_args=(--cuda-graph-bs-decode 1 4 8 12 16 24 32)
        role_args=(--enable-prefill-cp --attn-cp-size 8 --cp-strategy interleave --mamba-track-interval 512
            --ep-num-redundant-experts 16 --init-expert-location "$SCRIPT_DIR/balanced_r16.json"
            --ep-dispatch-algorithm static --hybrid-cache-checkpoints-level 3 --max-mamba-cache-size 200)
        ;;
    decode)
        host=$D_HOST; port=$D_PORT
        chunk=16384; max_running=256; mem_frac=0.9
        attn_dp=8
        graph_args=(--cuda-graph-bs-decode 1 4 8 12 16 24 32 40 48 56 64 80 96 112 128)
        export HCCL_IF_BASE_PORT=61010 HCCL_NPU_SOCKET_PORT_RANGE=61010-61020
        export SGLANG_DECODE_STATE_FREE_RADIX=1
        export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0
        export SGLANG_ENABLE_SPEC_V2=1 SGLANG_SPEC_ENABLE_OVERLAP_REFLOW=1 SGLANG_NPU_USE_MULTI_STREAM=1
        role_args=(--disaggregation-decode-extra-slots 4 --disaggregation-decode-enable-radix-cache --max-mamba-cache-size "256")
        steps=3; draft_tokens=4
        ;;
    esac
    export SGLANG_HOST_IP="$host"

    # ---- KV 传输：mooncake + memfabric ----
    export SGLANG_MOONCAKE_TRANSFER_ENGINE=tent MF_PROTOCOL=device_urma
    export SGLANG_TENT_CONFIG_OVERRIDE='{"log_level":"info","metrics":{"enabled":false},"transports":{"rdma":{"enable":false},"tcp":{"enable":false},"nvlink":{"enable":false},"ascend_direct":{"enable":false},"memfabric":{"enable":true}}}'
    if [[ $dry == 0 ]]; then
        mf_dir=$(python3 -c 'from importlib.metadata import distribution; print(distribution("memfabric_hybrid").locate_file("memfabric_hybrid/lib"))' 2>/dev/null || true)
        [[ -n ${mf_dir} && -r "$mf_dir/libmf_smem.so" ]] && export LD_LIBRARY_PATH="$mf_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

    fi

    # ---- 运行时开关 ----
    unset ASCEND_LAUNCH_BLOCKING
    export SGLANG_NPU_PROFILING=0 SGLANG_OPT_FUSE_MHC_POST_PRE=0
    export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
    export SGLANG_ENABLE_JIT_DEEPGEMM=False SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
    export SGLANG_OPT_USE_TILELANG_MHC_PRE=False SGLANG_OPT_USE_TILELANG_MHC_POST=False
    export HCCL_BUFFSIZE=1024 DEEPEP_HCCL_BUFFSIZE=1024
    export TORCHDYNAMO_DISABLE=1 TASK_QUEUE_ENABLE=0 PYTHONUNBUFFERED=1

    args=(
        --model-path "$MODEL" --served-model-name GLM-5.3-Flash
        --quantization modelslim --load-format auto --trust-remote-code
        --device npu --attention-backend ascend
        --tp-size 8 --pp-size 1 --attn-dp-size "$attn_dp" --ep-size 8 --nnodes 1
        --moe-a2a-backend ascend_ops --speculative-moe-a2a-backend ascend_ops
        --moe-ascend-ops-config "$moe_cfg"
        --disaggregation-mode "$role" --disaggregation-bootstrap-port 19003
        --disaggregation-transfer-backend mooncake
        --context-length 133120 --chunked-prefill-size "$chunk" --max-prefill-tokens "$chunk"
        --mem-fraction-static "$mem_frac" --page-size 64 --max-running-requests "$max_running"
        --kv-cache-dtype fp8_e4m3
        --speculative-draft-model-path "$MODEL" --speculative-draft-kv-cache-dtype bf16
        --speculative-algorithm NEXTN --speculative-num-steps "$steps" --speculative-eagle-topk 1 --speculative-num-draft-tokens "$draft_tokens"
        --pre-warm-nccl --watchdog-timeout 1200 "${graph_args[@]}"
        --enable-metrics --enable-cache-report
        --host "$host" --port "$port"
        "${role_args[@]}"
    )
    run python3 -m sglang.launch_server "${args[@]}"
}
main
