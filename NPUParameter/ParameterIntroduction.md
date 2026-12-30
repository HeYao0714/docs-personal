参数 --enable-dsa-cache-layer-split

作用：
这是 DSA（DeepSeek Sparse Attention）模型在 prefill CP（上下文并行）下的显存优化。该参数把 GPU 上的 KV cache 和 indexer cache 按层切分到各个 CP rank 上，
每个 rank 只创建并维护一段连续层，从而降低每个 rank 的 KV 显存占用。读取非本 rank 拥有的层时，由该层的 owner rank 把对应缓冲区 broadcast 到非 owner rank 的小块 remote scratch buffer。
这是按层分配 cache 所有权，与计算时按 token 的 interleave 切分相互独立

约束：
- 仅支持 DSA 模型或 DeepSeek-V4 compressed-KV 系列；其中 DeepSeek-V4 compressed-KV 仅在 NPU 上实现
- 只能用于 PD 分离的 prefill worker（`--disaggregation-mode prefill` ）；decode worker 和非 PD worker 会直接报错
- 必须同时开启`--enable-prefill-cp --cp-strategy interleave`
- 传输后端：mooncake、mooncake_tcp，GPU 上还支持 nixl（NPU 仅 mooncake）
- GPU 要求`pp_size == 1` ；NPU 例外，允许 pp>1（例如 1P1D 32 卡用例使用 pp=4）
- 不作用于 draft worker；与`--cp-decode-attn-mode dp` 、Mistral Large 4 不兼容；在 NPU 上启用该参数时，INT8 indexer scale 会被拒绝
- 启用后，KV 需要 eager 分配，因此会自动跳过 post-capture KV sizing

当前已有用例：
- test_npu_dsa_cache_layer_split.py：NPU split pool 的构造、切分、读写、broadcast、prefetch 等大量细节
- test_npu_glm53_flash_layer_split.py：GLM-5.3-Flash 的 pool 选择准入规则、CP-TP group sharing 准入条件、prefetch 等
- test_npu_dsa_layer_split.py：NPU 层的所有权、PD 条目和 hybrid write 路径
- test_npu_dsv4_layer_split.py：DeepSeek-V4 compressed-KV 的 split pool
- test_npu_dsa_layer_split_transfer.py：Ascend PD transfer 的指针映射（prefill 侧只上报自己拥有的层，decode 侧上报全部层）
- test_npu_kv_capability.py：INT8 indexer 场景拒绝 layer split

端到端：精度与性能
test_npu_glm_5_3_w8a8_1p1d_32p_gsm8k.py
test_npu_glm_5_3_w8a8_1p1d_32p_in64k_out1_prefill.py



参数 --dcp-size

介绍 ：Decode Context Parallelism（DCP，解码上下文并行） 的开关参数
- 默认`1` （等价于关闭 DCP，走非 DCP 行为）。
- 派生字段：`attn_dcp_size` （attention TP 组内的 DCP 宽度）与`dcp_enabled` （`dcp_size > 1` ）。

工作原理
- KV 条带化：在已有的 TP 组内把 MLA KV 按 token 位置轮转分片：`dcp_size=c` 时 rank`r` 拥有位置`p mod c == r` ，每 rank 只存/读约`1/c` 的 KV。
- 虚拟容量放大：物理 token 容量`C` 、物理 page`P` 不变，但对外暴露的虚拟容量与 page 宽度放大`c` 倍；radix tree 也按`page_size * dcp_size` 分页。
- Attention 合并：每 rank 只算局部 shard 的 partial output + LSE，一次 packed all-to-all（或 AG+RS）后做 LSE merge，得到与非 DCP 等价的输出。
- 适用范围：主要作用于 absorbed MLA decode 与 static target verify；Kimi K3 上只作用于 MLA 层，KDA 状态不变；draft KV cache 是复制的（不按 DCP 条带化）。

配套参数：
- `--dcp-comm-backend` ：`ag_rs` /`a2a` /`fi_a2a` ，未设置时按平台自动解析。
- `--dcp-replicate-q-proj` ：在 a2a/fi_a2a 下本地复制 Q 投影，省掉 Q all-gather。

NPU 专属 DCP 单测：
- test_npu_dcp_helpers.py：`build_mla_dcp_mtp_mask` 、`get_mla_dcp_backend` 、`forward_mla_attention_npu` （DSA/LSE AG、dense a2a reduce）、`KvLayout` 。
- test_npu_dcp_extend_gather.py：NPU DCP extend gather（KV vs Q 选择、buffer 复用/扩容、plan 结构）。
- test_npu_dcp.py：NPU DSA+DCP metadata、packed forward、replicated Q。
- test_npu_dcp_index_k.py：index-K pool 的 rank-local slot、prefill plan、verify 分数保持。

端到端 / 精度 / PD / HiCache ：
测试文件	模型 / 拓扑	注册
test_dsv31_dcp8_gsm8k.py	DeepSeek-V3.1 TP8 DCP8（及 DCP4）GSM8K + max_total_num_tokens 检查 +（手动）与非 DCP logprob parity（CI 中 skip）	weekly, 8-gpu-h200
test_glm53_dcp2.py	GLM-5.3 NVFP4 TP4 DCP2 + MTP GSM8K	nightly, 4-gpu-b200
test_glm52_dcp4_hicache_amd.py	GLM-5.2 DCP4 + MTP + HiCache L2（含 evicted reload）	base-c, 8-gpu-amd-mi35x
test_kimi_linear_dcp4.py	Kimi Linear CuteDSL DCP4 GSM8K、decode CG/eager、physical capacity sanity	weekly, 4-gpu-b200
test_kimi_linear_dcp_dspark4.py	Kimi Linear DCP + DSpark static verify CUDA graph	weekly, 4-gpu-b200
test_qwen3p5_triton_dcp.py	Qwen3.5 Triton DCP4（TP4）GSM8K	nightly 4-gpu-b200；AMD CI
test_unified_fused_draft_dcp_smoke.py	unified memory pool + fused draft + DCP2 smoke	weekly, 4-gpu-b200
test_kimi_linear_pd_dcp4.py	PD：DCP1 prefill → DCP4 decode（token relayout），long-context needle、decode CG/eager、spec verify on decode	weekly, 8-gpu-b200
test_disaggregation_kimi_linear.py#L103 TestKimiLinearDCPDisaggregation	DCP 下 PD logprob parity	weekly, 4-gpu-h100
test_kimi_linear_unified_memory_dcp_blackwell.py	unified memory + DCP>1 两条 read-index 路径	extra-b, 4-gpu-b200
test_kimi_linear_unified_memory.py	含 TestKimiLinearUnifiedMemoryDCP	weekly, 4-gpu-h100
test_kimi_k3_b300.py / test_kimi_k31_b300.py / test_kimi_k31_low_latency_b300.py	Kimi K3/K3.1 大规模 DCP 组合（Balanced/MegaMoE/low-latency）	nightly / extra-b, 8-gpu-b300
test_xpu_dcp.py	XPU DCP decode/extend 与 full attention 一致；启动校验（triton backend / MLA / unshared KV heads 被拒）	extra-test-1-gpu-xpu
test_xpu_dcp_gsm8k.py	XPU DCP GSM8K 精度	nightly XPU
test_dcp_tp_alias_amd.py	ROCm TP8/DCP8 下 DCP 复用 TP、collectives 与参考一致（含 CUDA graph replay、QuickAllReduce 各模式）	base-c, 8-gpu-amd-mi35x
test_elastic_scale.py	弹性扩缩容与 DCP（--dcp-size 整除固定 attn_tp）组合	extra-b, 8-gpu-h200
test_npu_glm_5_3_w8a8_1p1d_32p_dcp_gpqa.py	NPU GLM-5.3 1P1D 32 卡 DCP GPQA 精度	NPU accuracy
test_npu_glm_5_3_1p1d_16p_dcp_mooncake_dummy.py	NPU GLM-5.3 1P1D 16 卡 DCP + HiCache mooncake L2/L3 命中率	NPU basic function




参数 --mm-global-cache-backend

介绍：
- 类型与默认值：该参数是字符串，默认值为`"mooncake"` ，目前唯一可选值也是`"mooncake"` ；传入其他值会被 argparse 拒绝。
- 生效位置与条件：该参数仅在 encoder server 的`_init_global_cache()` 中生效（server.py）。只有开启`--enable-mm-global-cache` 且当前为 rank 0 时，代码才会读取该值，并调用`EmbeddingStoreFactory.create_backend(...)` 创建存储后端。
- 后端实现：embedding_store.py 中的工厂只注册了`"mooncake"` ，对应 MooncakeEmbeddingStore。该实现复用`MooncakeBaseStore` 的环境变量或配置，key 前缀为`emb_` ；如果启用 EGM store pool，它会直接抛出`ValueError` 。如果传入未注册的后端，工厂会抛出`ValueError` 。
- 作用范围：该参数用于 EPD 或 encoder 分离部署中的多模态 embedding 全局缓存（见 epd_disaggregation.mdx），与`--encoder-transfer-backend` （只负责 encoder 输出传输）无关；该参数在普通 colocated server 上不会被使用。

新增测试用例：test_npu_mm_global_cache.py




参数  --min-free-slots-delay

介绍：
- 含义：延迟接收新的 prefill 请求，直到至少释放出 N 个 running-request 槽位，让这些请求一次性批量进入运行队列，而不是逐个进入。当单次请求进入运行队列的成本明显偏高时（例如 speculative decoding 需要额外执行一次 draft prefill），这个参数就有用。
- 默认值：`None` （不设置）。对于 DFlash 系列（`spec_algorithm.is_dflash_family()` ），当该参数未设置时会自动启用，并按公式`min(4, max(2, (limit + 5) // 6))` 计算；当`limit < 8` 时不启用。其他工作负载默认关闭。
- 取值语义（由 resolve_min_free_slots 处理）：
- 显式设置的值总是优先。
- 但如果`user_value <= 1` ，或者`user_value >= admission_cap` （admission_cap 是该 DP rank 可同时接纳的请求数上限，取`--max-running-requests` 除以`attn_dp_size` 后，再被`--max-running-requests-cap` 降低，且受`pp_max_micro_batch_size` 限制），
  就会禁用延迟，也就是最终结果为`None` 。原因是：阈值大于等于上限时，只要有请求在运行就永远达不到该阈值，所有请求进入运行队列时都会一直等待，直到运行批次清空。
- 运行时行为：在 MinFreeSlotsDelayer.should_delay 中判断，条件为`running_bs > 0 and num_allocatable_reqs < min_free_slots` ；在`Scheduler._prepare_prefill_admission` 中调用，遇到 chunked prefill 时会跳过该检查。
- 初始化与动态更新：`init_min_free_slots_delayer` 在 scheduler 启动时调用；通过`/set_internal_state` 修改 admission cap 时，会在 internal_state.py 重新计算。
- 与 pipeline parallelism 不兼容：如果同时使用 PP 和`min_free_slots_delay` ，validation_hook.py 会直接断言失败，因为每个 microbatch 的槽位受`pp-max-micro-batch-size` 限制，阈值可能永远无法达到。

新增测试用例：test_npu_min_free_slots_delay.py


