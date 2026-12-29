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
export PYTHONPATH=/home/jxx/sglang/python:$PYTHONPATH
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

P_IP=('192.168.25.214')
D_IP=('192.168.25.215')
MODEL_PATH=/home/weights/GLM-5.3-w4a8

LOCAL_HOST1=$(hostname -I | awk '{print $1}')
LOCAL_HOST2=$(hostname -I | awk '{print $2}')

# ====== Mooncake + TENT + MemFabric ======
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MOONCAKE_PACKAGE_DIR="$(python3 -c 'import pathlib,mooncake; print(pathlib.Path(mooncake.__file__).parent)' | tail -1)"
MEMFABRIC_PACKAGE_DIR="$(python3 -c 'import pathlib,memfabric_hybrid; print(pathlib.Path(memfabric_hybrid.__file__).parent)' | tail -1)"
export LD_LIBRARY_PATH="$MEMFABRIC_PACKAGE_DIR/lib:$MOONCAKE_PACKAGE_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MC_USE_TENT=1
export MC_TENT_CONF="$ROOT/memfabric_tent.json"
export MF_PROTOCOL=device_sdma
export MF_TRANSFER_TIMEOUT=10000
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true

unset MC_FORCE_TCP MF_DATA_OP_TYPE SGLANG_MF_SPLIT_PROTOCOLS

# =============================================================================
# prefill
# =============================================================================
for i in "${!P_IP[@]}"; do
    if [[ "$LOCAL_HOST1" == "${P_IP[$i]}" || "$LOCAL_HOST2" == "${P_IP[$i]}" ]]; then
        echo "role=prefill node=${P_IP[$i]} node_rank=$i"
        export ASCEND_MF_STORE_URL="tcp://${P_IP[0]}:24666"
        export ENABLE_PROFILING=0
        export PROFILING_PATH=/home/jxx/prof/split_on_allranks
        export PROFILING_RANKS=0,3,5,7
        export HCCL_BUFFSIZE=1000
        export MALLOC_CHECK_=3
        export HCCL_SOCKET_IFNAME=enp196s0f0
        export GLOO_SOCKET_IFNAME=enp196s0f0
        export DEEP_NORMAL_MODE_USE_INT8_QUANT=1
        export DEEPEP_HCCL_BUFFSIZE=2048
        # export HCCL_OP_EXPANSION_MODE=AIV
        export TASK_QUEUE_ENABLE=2
        export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128
        # 绕 PR 40165 潜伏缺陷：prepare 只在 indexer 内执行，PP 切点若落在 shared 层
        # （不跑 indexer）则 CP 元数据未准备 → SFA invalid GM。38是 full 层。
        export SGLANG_PP_LAYER_PARTITION=38,40
        export SGLANG_ENABLE_SPEC_V2=1
        export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
        export SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0
        export SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX=1
        # export ASCEND_LAUNCH_BLOCKING=1
        
        # pp-size 2，layer-split + --enable-dsa-cache-layer-split,--enable-hierarchical-cache, --disable-radix-cache,--enable-hierarchical-cache --hicache-write-policy write_back 
        python3 -m sglang.launch_server \
            --model-path $MODEL_PATH \
            --trust-remote-code \
            --attention-backend ascend --device npu --quantization modelslim \
            --host "${P_IP[$i]}" --port 30200 \
            --disaggregation-mode prefill \
            --disaggregation-transfer-backend mooncake \
            --tp-size 8 \
            --pp-size 2 \
            --disable-radix-cache \
            --enable-dsa-cache-layer-split \
            --load-balance-method round_robin \
            --reasoning-parser glm45 --tool-call-parser glm47 --served-model-name glm-5 \
            --mem-fraction-static 0.82 \
            --enable-prefill-cp --cp-strategy interleave --attn-cp-size 8 \
            --moe-a2a-backend deepep --deepep-mode normal \
            --chunked-prefill-size 8192 --max-prefill-tokens 65536 \
            --disable-shared-experts-fusion \
            --speculative-algorithm NEXTN --speculative-num-steps 1 --speculative-eagle-topk 1 --speculative-num-draft-tokens 2 \
            --disaggregation-bootstrap-port 8998
        break
    fi
done


# =============================================================================
# decode
# =============================================================================
for i in "${!D_IP[@]}"; do
    if [[ "$LOCAL_HOST1" == "${D_IP[$i]}" || "$LOCAL_HOST2" == "${D_IP[$i]}" ]]; then
        echo "role=decode node=${D_IP[$i]} node_rank=$i"
        export ASCEND_MF_STORE_URL="tcp://${P_IP[0]}:24666" 
        export SGLANG_SPEC_ENABLE_OVERLAP_REFLOW=1
        export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
        export SGLANG_ENABLE_SPEC_V2=1
        export HCCL_BUFFSIZE=1000
        export DEEPEP_HCCL_BUFFSIZE=1000
        export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128
        export TASK_QUEUE_ENABLE=0
        export HCCL_OP_EXPANSION_MODE=AIV
        export SGLANG_NPU_USE_MULTI_STREAM=1
        export HCCL_SOCKET_IFNAME=enp196s0f0
        export GLOO_SOCKET_IFNAME=enp196s0f0

        python3 -m sglang.launch_server \
            --model-path $MODEL_PATH \
            --trust-remote-code \
            --attention-backend ascend --device npu --quantization modelslim \
            --host "${D_IP[$i]}" --port 30200 \
            --disaggregation-mode decode \
            --disaggregation-transfer-backend mooncake \
            --tp-size 16 \
            --attn-dp-size 4 \
            --moe-a2a-backend deepep --deepep-mode low_latency \
            --cuda-graph-max-bs-decode 12 \
            --disable-shared-experts-fusion \
            --reasoning-parser glm45 --tool-call-parser glm47 --served-model-name glm-5 \
            --mem-fraction-static 0.82 \
            --load-balance-method round_robin \
            --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4
        break
    fi
