test_npu_keep_mm_feature_on_device.py
报错
  File "/sgl-workspace/sglang/python/sglang/srt/models/phi4mm.py", line 411, in get_image_feature
    pixel_values = torch.cat([item.feature for item in items], dim=0).type(dtype)
                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
RuntimeError: cat:../third_party/op-plugin/op_plugin/ops/opapi/CatKernelNpuOpApi.cpp:146 NPU function error: call aclnnCat failed, error code is 161002
[ERROR] 2026-12-12-12:33:09 (PID:44806, Device:2, RankID:-1) ERR00100 PTA call acl api failed.
[PID: 44806] 2026-12-12-12:33:09.455.367 AclNN_Parameter_Error(EZ1001): dim 1 of tensor 1 is [4], should be equal to tensor 0 [3].

test_npu_pp_single_node_extra.py
test_npu_rl_pause_resume_multi_tokenizer.py
test_npu_moe_rl_weight_updates_from_disk_and_tensor.py
test_npu_weight_loader_drop_cache.py
test_npu_config.py
报错
  File "/sgl-workspace/sglang/python/sglang/srt/hardware_backend/npu/graph_runner/npu_cudagraph_backend.py", line 609, in replay_with_input_update
    graph.replay()
  File "/usr/local/python3.12.15/lib/python3.12/site-packages/torch_npu/npu/graphs.py", line 640, in replay
    super().replay()
RuntimeError: replay:../torch_npu/csrc/core/npu/NPUGraph.cpp:404 NPU function error: c10_npu::acl::AclmdlRIExecuteAsync(model_ri_, stream), error code is 207005
[ERROR] 2026-12-12-11:25:18 (PID:39058, Device:0, RankID:-1) ERR00100 PTA call acl api failed
[Error]: Failed to apply for memory.
        Check the remaining storage space in the hardware environment.
[PID: 39058] 2026-12-12-11:25:18.544.437 Insufficient_Resources(EL0006): The resources are insufficient.
        Solution: Close applications not in use.
TraceBack (most recent call last):
        bind sq cq failed, model_id=28, retCode=0x7020023.[FUNC:AllocSqCqAndBindInternal][FILE:capture_model.cc][LINE:2018]
        Build SQ/CQ failed, stream_id=107, model_id=28, retCode=0x7020023.[FUNC:PreModelExecute][FILE:capture_model.cc][LINE:472]
        rtModelExecute execution failed, reason=driver error:resource alloc fail[FUNC:FuncErrorReason][FILE:error_message_manage.cc][LINE:76]
