## --retraction-policy 解析
### 1. 概念
`--retraction-policy` 是调度器在 解码阶段 KV cache 显存不足 时，决定"先把哪些正在运行的请求撤回（retract）"的策略开关。

- 定义位置： schedule.py
- 可选值：`length` （默认，保持原有行为）/`priority`
- 语义：
  - `length` ：优先撤回" 输出短、输入长 "的请求（重做代价小、释放的 KV 多）
  - `priority` ：优先撤回" 低优先级 "的请求，优先级方向与优先级调度一致 注意：retraction（撤回）≠ abort（中止）。被撤回的请求会被 重新入队 ，之后重跑 prefill，用户请求最终仍能正常返回；中止则是直接失败返回。
### 2. 作用与实现
核心逻辑分三处：

① 排序函数 _get_decode_retraction_order

返回"从最该保留 → 最该撤回"的顺序；撤回循环从列表 末尾 取，即末尾最先被撤回。

# length 策略的 key
def length_key(req):
    return (len(req.output_ids), -len(req.origin_input_ids))
# 降序排 → 输出越长越靠前（越该保留）；输出相同时输入越长越靠后（越该撤回）

# priority 策略的 key（前置 length_key 做 tie-break）
priority_sign = 1 if schedule_low_priority_values_first else -1
retraction_key(req) = (priority * (-priority_sign), *length_key(req))

- 默认`--schedule-low-priority-values-first=False` ：数值 大 的优先级更该保留 → 数值最小的最先被撤回
- 开启该开关：数值 小 的优先级更该保留 → 数值最大的最先被撤回
- 请求无优先级（`priority=None` ）时按"最不重要"处理（`sys.maxsize` 或`-sys.maxsize-1` ）
② 撤回循环 retract_decode

反复从末尾弹出请求并`release_req` 释放 KV，直到`check_decode_mem` 通过：

- 至少保留 1 个请求
- beam search 组无法撤回，直接 abort
- 释放成功 → 加入`retracted_reqs` （重排）；释放失败（无 KV backup）→ abort
- 连最后一个请求都放不下 → abort 它，避免调度器崩溃
③ 触发与善后 update_running_batch

`check_decode_mem()` 返回 False 时触发；被撤回请求通过 _add_request_to_queue(is_retracted=True) 重新入队。

前置校验 validation_hook.py ：`--retraction-policy priority` 必须搭配`--enable-priority-scheduling` ，否则启动即报错。

### 3. 流程图
flowchart TD
  A["每轮 decode 前<br/>update_running_batch"] --> B{"check_decode_mem 通过?<br/>或 SGLANG_TEST_RETRACT 触发?"}
  B -- 是 --> Z["正常 decode<br/>new_token_ratio decay_step"]
  B -- 否 --> C["_get_decode_retraction_order<br/>按 retraction_policy 排序"]
  C --> C1["length: key=(out_len, -in_len)"]
  C --> C2["priority: key=(±priority, out_len, -in_len)"]
  C1 --> D["beam_retraction_order 修正"]
  C2 --> D
  D --> E{"内存仍不足<br/>且剩余请求 > 1 ?"}
  E -- 否 --> H["filter_batch 保留剩余请求"]
  E -- 是 --> F["弹出末尾 = 最该撤回的请求"]
  F --> F1{"是 beam_group ?"}
  F1 -- 是 --> F2["abort 整组"]
  F1 -- 否 --> G["release_req 释放 KV"]
  G -- 成功 --> G1["加入 retracted_reqs"]
  G -- 失败/无 backup --> G2["abort 请求"]
  G1 --> E
  G2 --> E
  F2 --> E
  H --> I["retracted_reqs 重新入队<br/>_add_request_to_queue(is_retracted=True)"]
  I --> Z




## test_npu_retraction_policy.py 详解
文件： test_npu_retraction_policy.py

### 1. 用例定位
- 注册：`register_npu_ci(est_time=400, suite="full-1-npu-a3", nightly=True)` （ L18 ）——NPU nightly、单卡 A3、约 400s
- 标签：`[Test Category] Parameter` 、`[Test Target] --retraction-policy`
- 目标：在 真实 NPU 环境 下，通过把 KV cache 撑满，验证`--retraction-policy` 的两种取值（`length` /`priority` ）确实改变了"谁先被撤回"的行为
它属于我上一轮讲的验证矩阵里的 "(B) 端到端 —— 自然触发 KV 满" 这一类，而不是用`SGLANG_TEST_RETRACT` 强制撤回。

### 2. 模块级设置

os.environ["SGLANG_MAMBA_SSM_DTYPE"] = "bfloat16"

L20 ：被选模型 Qwen3.5-9B 含线性注意力/SSM 结构，需在启动前指定 SSM 状态 dtype。这是 导入期副作用 ，必须在`popen_launch_server` 之前生效。




### 3. 公共基类 BaseRetractionTest（L23-L55）
成员	作用
model = QWEN3_5_9B_WEIGHTS_PATH	来自 test_ascend_utils.py，即 .../Qwen/Qwen3.5-9B
setUpClass	"以 device=""npu"" 启动服务，other_args=cls._BASE_ARGS（各子类各自定义）"
return_stdout_stderr=(out,err)	把服务进程日志重定向到文件，供后续断言检索
"env={""SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION"": ""128""}"	"内存规划时把""预估新生成 token 数""裁剪到 128（默认 4096，见 schedule_policy.py）。目的是让调度器对内存占用估得更小、更激进地塞请求，从而更容易把 KV 撑满触发撤回"
tearDownClass	kill_process_tree 并关闭日志句柄
_read_logs	flush 后重新打开文件读取（不 close 原句柄），保证后台 dump 线程仍能继续写

设计要点：基类只负责"起服务 + 抓日志"，具体启动参数和断言交给两个子类。




### 4. TestRetractionPolicyLength（L58-L185）—— 默认策略
目标 ：KV 满时，`length` 策略优先撤回"输出短、输入长"的请求。

启动参数 （ L80-L93 ）：

参数	作用
--attention-backend ascend	NPU 后端
--disable-cuda-graph	避免捕获固定 batch，便于触发动态内存压力
--disable-radix-cache	关闭前缀缓存复用，两条请求各占独立 KV，内存压力可控可复现
--mem-fraction-static 0.31	只用 31% 显存做静态 KV 池
--max-total-tokens 1152	把 KV 池压到极小——这是触发撤回的关键
--enable-metrics	采集撤回指标
--log-level debug	抓 KV cache pool is full. Retract requests. 日志

请求设计 （ L105-L151 ）：

- short：`"[LEN_SHORT] The capital of France is"` ，`rid=short-req`
- long：`"[LEN_LONG] " + "The history ... " * 20 + "... France is"` ，`rid=long-req`
- 两者`temperature=0` 、`max_new_tokens=512` 、 `min_new_tokens=512` → 强制两条都生成正好 512 个 token，输出长度相等 。这正是为了让`length` 策略的 tie-break 落到"输入更长者先撤"上（回看排序 key`(len(output_ids), -len(origin_input_ids))` ）
- 用两个线程并发发送，`join` 等待完成
断言 （ L159-L185 ）：

1. 日志含`"KV cache pool is full. Retract requests."` —— 证明 真的发生了撤回 （否则测试没意义）
2. 两条输出都含`"Paris"` —— 证明撤回后 重跑结果正确
3. `long.retractions > short.retractions` —— 证明`length` 策略方向正确



### 5. TestRetractionPolicyPriority（L188-L321）—— 优先级策略
目标 ：`priority` 策略下，KV 满时优先撤回 低优先级 请求。

启动参数差异 （ L204-L222 ）：

- `--retraction-policy priority` （必选），并配`--enable-priority-scheduling` （否则启动即被 validation_hook.py 拒绝）
- `--schedule-conservativeness 0.0` —— 最激进调度，尽快塞请求，更易触发撤回
- `--disable-priority-preemption` —— 关闭优先级抢占 ，让压力只走 retraction 路径，避免 preemption 干扰计数
- 注意：这里 没有`--enable-metrics` （与 length 用例的细微差异）
请求设计 （ L230-L287 ）：

- 两条 相同 的长输入，均`min=max=512`
- `priority=0` （low-req）先发，`sleep(0.5)` 后发`priority=20` （high-req）
- 未开`--schedule-low-priority-values-first` → 默认数值大者更重要 →`priority=0` 先被撤回
断言 （ L289-L321 ）：

1. 日志含`"KV cache pool is full. Retract requests."`
2. 两条输出都含`"paris"` （不区分大小写）
3. `low.retractions > high.retractions` —— 证明`priority` 策略方向正确
### 6. 数据是如何被断言的（机制串联）
- `num_retractions` 来自响应`meta_info` （ tokenizer_manager.py ），底层是每请求的`req.retraction_count`
- 每次撤回在重排时`self.retraction_count += 1` （ schedule_batch.py ）
- 排序由`_get_decode_retraction_order` 决定，撤回循环 从列表末尾弹出 （ retract_decode ）
所以"谁排最后 → 谁被反复撤回 → 谁的`num_retractions` 更大"，两个用例都是用这个 计数差 来间接断言排序方向。
