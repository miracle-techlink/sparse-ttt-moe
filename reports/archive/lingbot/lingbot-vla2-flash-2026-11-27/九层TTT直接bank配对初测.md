# 九层 TTT 的 direct-bank 采样初测

**合成推理原型；无预训练、无机器人质量结论。** 同进程固定 checkpoint/输入：A100、B1、三张224²全零图、4文本token、50动作token+1 state token、S=10、BF16，prefix KV cache，FlashAttention配置，joint eager，deploy compile，Robby fused MoE 禁止回退。由于机器上的视觉 Conv3d 退化，使用 linear patch 实验替代；不能称为未修改官方部署。TTT 按 `[0,4,8,12,16,20,24,28,32]` 插入动作MoE旁路，32个快专家、逐token top4、d=128/h=256、scale=.1；快权重与上下投影随机，未训练。

本次 `backend=tilelang_direct` 用独立的 TileLang 路径直接索引 session 的 FP32 fast bank，不再为每个 token 先经 PyTorch `_gather` 物化整份 fast state；原 LingBot 路由语义在插件中重新计算选择。其专用kernel和真实51-token hook有单独GPU数值测试，不应把这个benchmark视作全部TTT路径都融合，也不代表feedback写入已TileLang化。

每阶段至少3次预热，并等待连续2次无新增graph；无profiler的GPU-ready tensor→动作 tensor 同步主机墙钟，10次样本：

| 阶段 | p50 ms | p95 ms | 采样新graph |
|---|---:|---:|---:|
| no-hook baseline前 | 257.80 | 307.21 | 0 |
| hook、scale=0 | 262.32 | 266.74 | 0 |
| 9层 direct-bank TTT | 706.94 | 726.42 | 0 |
| no-hook baseline后 | 264.07 | 270.60 | 0 |

非零路径相对前后夹心约新增 **443–449ms**；p95只有10个样本，不能作为稳定尾延迟。不同阶段图稳定不代表没有 Dynamo graph break。

相较独立前次 [九层物化读取实验](九层TTT配对初测.md)，该实验每次进程的 nonzero p50 分别是 706.94 vs 793.00ms，但其 no-hook基线也分别约258–264 vs298–300ms。分别减去各自前后夹心基线，新增成本范围约443–449 vs493–496ms；两项在不同进程/时段运行，**不能严格归因为单一kernel收益**，应在同一进程加入切换/多轮配对后再下结论。

## 路径可见性与更新

每层独立 track_reads 诊断均读10次；该诊断开启Python计数，不计入性能。正式 `track_reads=False` 计时路径随后单独做同一 sampler 的实际 fast-bank 重绑定：5次固定输入A/A相对 L2最大 **0.00443**；全零与人工50倍bank的动作输出相对 L2 **0.03416**，超过预设3倍A/A门槛，输出有限。人工50倍只在性能采样后诊断，非正式权重，也不能用于任务质量判断。此前10倍bank的实验未超过保守门槛，已保存 partial，不当作有效完整配对。

1次独立合成 latent feedback 同步写 **46.84ms**；写入后紧接一次完整采样 **755.70ms**，相关阶段无新增graph；9层W1/W2更新L2都非零。只有一次，更新逻辑仍为PyTorch+安全检查，且不是机器人反馈，不能报告稳态反馈延迟或任务学习成功。强人工重绑定诊断支持该执行路径可读不同状态，但不单凭此证明细小合成反馈对机器人行为有意义。

四个计时窗口内NVML以2秒间隔轮询GPU0，每个窗口及其前后各2秒只观察到单个GPU0宿主PID 1070347（出现时间/13GiB显存与本测试进程一致；无直接shell PID映射）。无法排除轮询盲区短时并发。

[完整 JSON](paired-9-direct-v2.json)、[原始日志](paired-9-direct-v2.log)、[设备/进程监控](gpu-monitor-paired9-direct-v2.log)、[paired脚本快照](paired_lingbot_sampling-direct-v2.py)。旧 direct v1 未通过10倍bank强可见性门槛，只保留 [partial](paired-9-direct-v1.json.partial.json)。
