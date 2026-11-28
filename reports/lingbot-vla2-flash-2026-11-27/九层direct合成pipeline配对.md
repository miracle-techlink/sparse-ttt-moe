# 9层 direct-bank TTT：同一进程合成 pipeline 配对

2026-11-27 A100 GPU0；本实验没有训练、机器人传感器或下发。使用严格加载的已有 LingBot 10000-step checkpoint，B=1、BF16、3张224²全零图、4文本 token、动作块50、10次去噪、KV cache，fused MoE 禁 fallback，FlashAttention视觉配置和 deploy compile 包装；joint attention eager。为避开本环境视觉 Conv3d 退化，使用等价 linear patch 的实验实现。输入是合成，不能推导任务成功率。

9层 `[0,4,8,12,16,20,24,28,32]` 随机非零 TTT 旁路，d128/h256、32专家、逐token top4、scale=.1、`tilelang_direct`，直接从 session fast bank 读，仍保留PyTorch部分路由/打包；不等于已预训练的原生 TTT-MoE。每次流匹配采样冻结state，不在去噪时写物理反馈。

模型计时为 GPU-ready tensor→GPU 动作 tensor 的同步主机墙钟；pipeline 计时为 CPU 图像/文本 processor + H2D + 模型采样 + D2H，固定噪声复制在计时外；都不包含相机采集、归一化以外的机器人前后处理、通信或控制。no-hook基线在挂hook之前与移除之后均测；每阶段至少3次模型预热、10次模型采样。pipeline 各阶段另外预热2次并采5次。所有6个输入的 is_inference 属性与 GPU-ready 输入一致，pipeline逐次硬检查；测试采样期每次新增图0。

| 阶段 | GPU-ready p50 / p95 ms，n=10 | 合成 pipeline p50 / p95 ms，n=5 |
|---|---:|---:|
| 原模型 no-hook 前 | 269.10 / 273.16 | 277.67 / 281.60 |
| 已装 hook、scale=0 | 264.78 / 281.65 | 未测（零scale短路TTT读取） |
| 9层非零TTT | 759.51 / 778.38 | 746.08 / 761.79 |
| 移除hook后的原模型 | 252.82 / 257.81 | 257.94 / 265.38 |

pipeline 相对前后夹心 p50 的差为约 **468–488ms**；gpu-ready相对前后为约 **490–507ms**。两种口径采样不同批次，且各 n 仅5/10，看到 pipeline p50 低于 GPU-ready 是波动，不能用作负预处理成本或将p95相加。前后基线也有约20ms漂移；不能外推不同机器人/层数/硬件。

独立、带track_reads的诊断9层每层10次，正式计时关闭计数。对同一个正式 `track_reads=False` 编译路径，人工置零与50倍fast bank的模型输出相对L2差 **0.03414**，超过五次固定输入A/A最大相对差0.00429的3倍；人工状态仅用于可见性判别，诊断完全在性能采样后。1次同步synthetic latent feedback写入52.86ms、写后完整GPU-ready采样780.85ms；一次样本、PyTorch更新，不构成真实触觉反馈或稳态p95。

**编译局限：**日志中九层hook按 `layer == ...` 专门化达到默认 `torch._dynamo.config.recompile_limit=8`，超出后可能回退eager；另有视觉 `image_grid_thw...tolist()` 中 `aten._local_scalar_dense` 的Inductor编译异常并产生graph break。每次采样新增graph=0不能证明所有算子均被编译，也不能将这份数据称为无回退整图。将limit设为32是待执行的独立消融，不能据此预判收益。

GPU0 2秒 NVML轮询按各模型及pipeline采样窗口各扩2秒检查，仅观察到单个宿主PID 1112582，其出现时段与本模型进程相符；没有shell PID直接映射且有2秒盲区。两个既有GPU1/7进程未被操作。

[原始 JSON](paired-9-direct-pipeline.json)、[guard与运行日志](paired-9-direct-pipeline.log)、[NVML进程监控](gpu-monitor-paired9-direct-pipeline.log)、[paired源码快照](paired_lingbot_sampling-pipeline.py)、[benchmark源码快照](benchmark_lingbot_sampling-pipeline.py)。另一次9层direct仅GPU-ready的配对见 [报告](九层TTT直接bank配对初测.md)，不同进程无法作严格单项归因。
