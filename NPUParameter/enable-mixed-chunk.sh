`--enable-mixed-chunk` 定义在 schedule.py ：
 Enabling mixing prefill and decode in a batch when using chunked prefill.（默认`False` ）
含义： 在分块预填充（chunked prefill）场景下，允许把「正在 decode 的请求」和「新到达的 prefill chunk」塞进同一个 forward batch ，用一个新的前向模式`ForwardMode.MIXED` 表示（ forward_mode.py ）。它是「prefill 和 decode 的混合批」，不是新的算子。

注意两个前提：

- 必须开启 chunked prefill（`chunked_prefill_size` 有效）。代码里`is_mixed_chunk` 是二者的与： scheduler.py

self.is_mixed_chunk = (
    self.chunked_prefill_size is not None and get_schedule().enable_mixed_chunk
)
- 它是 调度层 开关，不改变用户 API。

## 二、为什么需要它（动机）
不开 mixed 时，SGLang 的 step 是「非 prefill 即 decode」的：当有长 prompt 被切成多个 chunk 做 prefill 时，这些 step 里 GPU 只跑 prefill， 已经在 decode 的请求被推到后面 ，造成：

- decode 的 ITL（inter-token latency）出现尖刺/抖动；
- GPU 在 prefill-heavy 的 step 里 decode 侧算力闲置。
mixed chunk 让每个 step 同时 推进「新 prefill chunk」和「已有 decode token」，把两类工作揉在一个 batch 里摊销。

## 三、作用与收益
收益	代价
decode 尾延迟更平滑，ITL 抖动下降	prefill/decode 两类 token 混在一个 batch，attention 元数据需区分处理
GPU 利用率更高，prefill 不再独占 step	与若干特性不兼容（见第五节）
长 prompt + 高并发在线服务场景收益明显	KV 预算需同时满足 prefill + decode

## 四、工作机制（关键代码路径）
### 1. 调度：何时合并（get_new_batch_prefill）
先按正常流程组装 prefill batch、`prepare_for_extend` ；随后在 scheduler.py L5153-L5192 判断是否合并 running（decode）批：

- 条件：`is_mixed_chunk` 且 running batch 非空，且 无 return_logprob 、 无 input_embeds（多模态） 、 无 beam （这些限制在代码注释里明说）。
- 合并动作：剔除本 step 将完成的 decode 请求 →`check_decode_mem()` 检查 KV 是否放得下 decode 这一步 →`prepare_for_decode()` +`mix_with_running()` 。
- 合并后`forward_mode = MIXED` ，`decoding_reqs` 记录属于 decode 的行（ schedule_batch.py L1241-L1242 ）。
- 若 KV 不够，decode 这批本 step 不参与，留到下一个 decode step（不会触发 retract）。
另外，token 预算里包含了 mixed 的 decode 行：`num_mixed_decode_tokens = running_bs if is_mixed_chunk else 0` （ L4817 ），用于 chunked_prefill_size / max_prefill_tokens 的裁剪。

flowchart TD
    A[make_batch: 一个调度 step] --> B[get_new_batch_prefill 组装 prefill batch<br/>prepare_for_extend]
    B --> C{is_mixed_chunk ?<br/>chunked_prefill_size 有效 且 开了开关}
    C -- 否 --> Z[new_batch.decoding_reqs = None<br/>本 step 纯 prefill]
    C -- 是 --> D{running_batch 非空<br/>且无 logprob<br/>且无 input_embeds<br/>且无 beam}
    D -- 否 --> Z
    D -- 是 --> E[剔除本 step 将完成的 decode 请求]
    E --> F{check_decode_mem?<br/>KV 够 decode 这一步吗}
    F -- 否 --> G[这些 decode 本 step 不跑<br/>下个 decode step 再跑]
    F -- 是 --> H[prepare_for_decode + mix_with_running]
    G --> R[返回 new_batch forward]
    H --> I[forward_mode = MIXED<br/>decoding_reqs = running reqs<br/>running_batch 清空]
    I --> R

### 2. 执行：MIXED batch 怎么跑
flowchart LR
    M[ForwardMode.MIXED] --> E1[eager_runner:<br/>非 MLU/NPU/CP 时<br/>转成 EXTEND 形状执行]
    M --> E2[prefill CUDA graph:<br/>要求 prefill backend = BREAKABLE/FULL<br/>否则 assert 失败]
    M --> E3[metrics/reporter:<br/>用 decoding_reqs<br/>切分 prefill 行 / decode 行]

- eager： eager_runner.py L204-L216 把混合批当「扩展批（extend）」执行——decode 尾在混合批里退化为「1 token 的 extend」；MLU/NPU 保留 MIXED 走各自专用路径，CP 保留 MIXED 以跳过 zigzag。
- CUDA graph： prefill_cuda_graph_runner.py L424-L431 断言 prefill graph 后端必须是`BREAKABLE` 或`FULL` ，否则报错。
- 统计： metrics_reporter.py L461-L463 用`batch.decoding_reqs` 区分哪些行是 prefill、哪些是 decode。
## 五、限制与不兼容（决定「该验证哪些负向组合」）
代码中会对 mixed 做「静默关闭」或「直接报错」：

- 会强制关闭`enable_mixed_chunk` ：确定性推理（ attention_hook.py L638-L646 ，因为混合批会让 decode 结果依赖是否有 prefill 同批）、dLLM 扩散模型（ dllm_hook.py L115-L123 ）、DFLY 投机（ speculative_hook.py L532-L534 ）。
- 直接报错 ：HiSparse（ hisparse_hook.py L104-L105 ）、MegaMoE layernorm-SP（ layernorm_sp_hook.py L53-L57 ）、`--enable-encoder-swa-bounded-replay` （ deepseek_v4_hook.py L367-L375 ）。
- 标记为 unsupported ：CP/TP group sharing（ cp_tp_group_sharing_hook.py L90 ）。
- 调度层限制：`return_logprob` 、`input_embeds` 、beam search 不参与混合。
## 六、如何全面验证
### 关键前提：负载必须能触发混合
这一点最容易踩坑： 纯冷 prefill（一次性把 prompt 全丢进去）永远进不了`mix_with_running` ，因为那一刻没有 decode 请求。要验证必须构造「 已有 decode 在跑 + 持续有新 prefill 到达 」的负载，并把`--chunked-prefill-size` 调到足够小（如 32/128），让 prompt 被切成多个 chunk，让混合真正发生。（此前 NPU mixChunk 验证就因此失败过：纯冷 prefill 负载无法验证混批。）

flowchart TD
    S[启动: --enable-mixed-chunk<br/>--chunked-prefill-size 小值 如128] --> Q{负载形态}
    Q -- 纯冷 prefill 一次性打入 --> N[永不触发 mixed]
    Q -- 并发 decode + 持续到达的长 prefill --> Y[进入 mix_with_running]
    Y --> V1[精度: GSM8K / MMLU vs 基线]
    Y --> V2[正确性: 输出与关闭 flag 一致, 无崩溃]
    Y --> V3[观测: forward_mode = MIXED 出现<br/>或 decode ITL 在长 prefill 期间不出现尖刺]
    Y --> V4[内存: SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY=1]
    Y --> V5[组合矩阵: spec / dp-attn / overlap 开-关<br/>radix 开-关 / mem-fraction 压低压出 KV 不够分支]

### 验证维度与判据
1. 是否真的进入混合路径 （核心）
   
   - 观测`batch.forward_mode == ForwardMode.MIXED` /`batch.decoding_reqs` 非空（临时打日志或探针）；
   - 行为侧：长 prefill 进行期间，正在 decode 的请求 ITL 没有出现「被 prefill 独占 step」造成的尖刺。
2. 正确性/精度
   
   - 同一模型/负载，对比`--enable-mixed-chunk` 开/关的 GSM8K、MMLU 等精度（阈值与基线一致）；
   - 可用`--disable-radix-cache` 变体排除前缀缓存干扰。
3. 边界与组合矩阵
   
   - chunked-prefill-size 取 32 / 128 / 256；
   - overlap 调度开/关；
   - 投机解码组合（EAGLE3 / DFLASH / DSPARK）；
   - DP attention（`--dp-size N --enable-dp-attention` ，注意旧的`--attn-dp-size` 已废弃）；
   - 不同 attention / CUDA graph 后端（务必覆盖`BREAKABLE` /`FULL` ，以及尝试`disabled` 看是否被混合触发 assert）；
   - `--mem-fraction-static` 压低压出 KV 不够的分支（decode 本 step 不参与）。
4. 内存/稳定性
   
   - `SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY=1` 检测 KV 泄漏/越界；
   - 长跑无 abort、无 OOM。
5. 负向验证（不兼容组合）
   
   - 断言：开确定性推理 / dLLM / DFLY 时 mixed 被自动关闭；
   - 断言：开 HiSparse / megaMoe-layernorm-SP / encoder-swa-bounded-replay 时报错。
