pkill -9 python3
pkill -9 sglang

# cpu高性能
echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0
sysctl -w kernel.sched_migration_cost_ns=50000

# 绑核
export SGLANG_SET_CPU_AFFINITY=1

# 设置PYTHONPATH
export PYTHONPATH=/mnt/share/jxx/sglang/python:$PYTHONPATH
unset https_proxy
unset http_proxy
unset HTTPS_PROXY
unset HTTP_PROXY
unset ASCEND_LAUNCH_BLOCKING
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

# 内存碎片
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32

export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=600
# P has CP but D has none: KV transfer must involve all CP ranks (both sides)
export SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1

P_IP=('141.61.81.109')
D_IP=('141.61.81.110')
MODEL_PATH=/mnt/share/weight/GLM-5.2-W4A4C8-mxfp4

LOCAL_HOST1=$(hostname -I | awk '{print $1}')
LOCAL_HOST2=$(hostname -I | awk '{print $2}')

# =============================================================================
# prefill
# =============================================================================
for i in "${!P_IP[@]}"; do
    if [[ "$LOCAL_HOST1" == "${P_IP[$i]}" || "$LOCAL_HOST2" == "${P_IP[$i]}" ]]; then
        echo "role=prefill node=${P_IP[$i]} node_rank=$i"
        export ASCEND_MF_TRANSFER_PROTOCOL="device_urma"
        export ASCEND_MF_STORE_URL="tcp://${P_IP[0]}:24666"
        export TASK_QUEUE_ENABLE=2
        export ENABLE_PROFILING=0
        export HCCL_BUFFSIZE=1000
        export DEEPEP_HCCL_BUFFSIZE=2048
        export MALLOC_CHECK_=3
        export HCCL_SOCKET_IFNAME=enp34s0f1
        export GLOO_SOCKET_IFNAME=enp34s0f1
        # Note: DEEPEP_NORMAL_LONG_SEQ_* is NOT used (native long-seq path
        # double-frees on this deep_ep build); small chunks instead keep the
        # per-rank dispatch <= the default capacity.
        export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512
        export SGLANG_ENABLE_SPEC_V2=1
        export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
        export SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0
        export SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX=1

        # pcp interleave
        # python3 -m sglang.launch_server \
        #     --model-path $MODEL_PATH --trust-remote-code \
        #     --attention-backend ascend --device npu --quantization modelslim \
        #     --disaggregation-transfer-backend ascend --disaggregation-mode prefill \
        #     --tp-size 8 \
        #     --speculative-algorithm NEXTN --speculative-num-steps 1 --speculative-eagle-topk 1 \
        #     --speculative-num-draft-tokens 2 --disable-shared-experts-fusion \
        #     --moe-a2a-backend deepep --deepep-mode normal \
        #     --load-balance-method round_robin \
        #     --reasoning-parser glm45 --tool-call-parser glm47 --served-model-name glm-5 \
        #     --disable-radix-cache \
        #     --host "${P_IP[$i]}" --port 30200 \
        #     --enable-prefill-cp --cp-strategy interleave --attn-cp-size 8 \
        #     --mem-fraction-static 0.87 --disaggregation-bootstrap-port 8998

        # pcp zigzag
        python3 -m sglang.launch_server \
            --model-path $MODEL_PATH --trust-remote-code \
            --attention-backend ascend --device npu --quantization modelslim \
            --disaggregation-transfer-backend ascend --disaggregation-mode prefill \
            --tp-size 8 \
            --speculative-algorithm NEXTN --speculative-num-steps 1 --speculative-eagle-topk 1 \
            --speculative-num-draft-tokens 2 --disable-shared-experts-fusion \
            --moe-a2a-backend deepep --deepep-mode normal \
            --load-balance-method round_robin \
            --reasoning-parser glm45 --tool-call-parser glm47 --served-model-name glm-5 \
            --disable-radix-cache \
            --host "${P_IP[$i]}" --port 30200 \
            --enable-prefill-cp --cp-strategy zigzag --attn-cp-size 8 \
            --skip-server-warmup \
            --mem-fraction-static 0.87 --disaggregation-bootstrap-port 8998
        
        # baseline
        # python3 -m sglang.launch_server \
        #     --model-path $MODEL_PATH --trust-remote-code \
        #     --attention-backend ascend --device npu --quantization modelslim \
        #     --disaggregation-transfer-backend ascend --disaggregation-mode prefill \
        #     --tp-size 8 \
        #     --speculative-algorithm NEXTN --speculative-num-steps 1 --speculative-eagle-topk 1 \
        #     --speculative-num-draft-tokens 2 --disable-shared-experts-fusion \
        #     --moe-a2a-backend deepep --deepep-mode normal \
        #     --load-balance-method round_robin \
        #     --reasoning-parser glm45 --tool-call-parser glm47 --served-model-name glm-5 \
        #     --mem-fraction-static 0.80 --disable-radix-cache \
        #     --host "${P_IP[$i]}" --port 30200 --disaggregation-bootstrap-port 8998
        break
    fi
done


# =============================================================================
# decode
# =============================================================================
for i in "${!D_IP[@]}"; do
    if [[ "$LOCAL_HOST1" == "${D_IP[$i]}" || "$LOCAL_HOST2" == "${D_IP[$i]}" ]]; then
        echo "role=decode node=${D_IP[$i]} node_rank=$i"
        export ASCEND_MF_TRANSFER_PROTOCOL="device_urma"
        export ASCEND_MF_STORE_URL="tcp://${P_IP[0]}:24666"
        export SGLANG_SPEC_ENABLE_OVERLAP_REFLOW=1
        export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
        export SGLANG_ENABLE_SPEC_V2=1
        export HCCL_BUFFSIZE=1000
        export DEEPEP_HCCL_BUFFSIZE=2048
        export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128
        export TASK_QUEUE_ENABLE=0
        export SGLANG_NPU_USE_MULTI_STREAM=1
        export HCCL_SOCKET_IFNAME=enp34s0f1
        export GLOO_SOCKET_IFNAME=enp34s0f1

        python3 -m sglang.launch_server \
          --model-path "$MODEL_PATH" \
          --disaggregation-mode decode \
          --tp-size 8 \
          --dp-size 2 --enable-dp-attention \
          --mem-fraction-static 0.8 \
          --max-running-requests 64 \
          --attention-backend ascend --device npu --quantization modelslim \
          --served-model-name glm-5 \
          --moe-a2a-backend deepep --deepep-mode low_latency \
          --cuda-graph-max-bs-decode 12 \
          --disaggregation-transfer-backend ascend \
          --watchdog-timeout 9000 \
          --tokenizer-worker-num 8 \
          --disable-shared-experts-fusion --dtype bfloat16 --load-balance-method round_robin \
          --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
          --reasoning-parser glm45 --tool-call-parser glm47 \
          --trust-remote-code \
          --host "${D_IP[$i]}" --port 30200
        break
    fi
done




set -u

ROUTER_PORT="${ROUTER_PORT:-30000}"
PREFILL_IP="${PREFILL_IP:-141.61.81.109}"
DECODE_IP="${DECODE_IP:-141.61.81.110}"
SVC_PORT="${SVC_PORT:-30200}"
BOOTSTRAP_PORT="${BOOTSTRAP_PORT:-8998}"

python3 -m sglang_router.launch_router \
  --host 0.0.0.0 \
  --port "$ROUTER_PORT" \
  --pd-disaggregation \
  --policy round_robin \
  --prefill "http://${PREFILL_IP}:${SVC_PORT}" "$BOOTSTRAP_PORT" \
  --decode "http://${DECODE_IP}:${SVC_PORT}"
