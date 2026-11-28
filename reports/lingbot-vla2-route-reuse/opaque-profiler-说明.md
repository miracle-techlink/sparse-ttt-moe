# 复用路由与 opaque 后端：实际执行次数检查

这是配对延迟实验之外的独立 profiler rollout。相同 A100、checkpoint、模型形状和 `tilelang_opaque` 后端，warmup 之后执行一次 rollout；使用非零随机 bank、scale 0.1，`track_reads=False`。9 个 TTT 层在 10 次去噪中分别执行，理论共 90 次读取。它不测物理任务精度，也不用于计算无 profiler 延迟。

Kineto trace 包含 90 条名为 `sparse_ttt::_token_routed_read` 的 CPU op 事件，External id 互不相同。对每个 External id 关联 GPU kernel 事件：90 次均各对应 3 个 `main_kernel`，共 270 条；270 个 GPU correlation ID 不重复，且没有额外不属于这些 op 的同名 `main_kernel`。三个 grid `(204,2,1)`、`(204,1,1)`、`(51,1,1)` 均各出现 90 次。不要将名称包含该算子名的 Triton CPU 事件和 custom op CPU 事件相加；不要仅凭通用 kernel 名归因。重现统计：`python3 analyze-opaque-trace.py`。

原始轨迹 `opaque-kernel-trace.json`，汇总 `opaque-kernel-profile.json`，执行日志 `profile-opaque.log`，脚本 `benchmark-profile-opaque.py` 与 `run-profile-opaque.sh`。原始文件也在 A100 的 `/home/liuyue/sparse-ttt-a100-20261127-ytSeTg/route-reuse-study/results/`。GPU 0 NVML 监控 `gpu-monitor-profile-opaque.log` 覆盖 2026-11-27 09:15:19–09:18:38 UTC，约 2 秒采样，GPU 0 只观测到该测试 PID 2822599；采样间的短暂并发无法排除，其他两个 PID 属于其他 GPU。时间数值本身会受到 profiler 扰动。
