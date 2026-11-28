# 九层 direct TTT：Dynamo 重编译上限消融

2026-11-27，A100-SXM4-80GB；独立进程在创建 server 和编译包装前设定 `torch._dynamo.config.recompile_limit=32`，`accumulated_recompile_limit=256`。对照轮为默认上限 8。两轮不是随机交叉实验，不能把差值归因于上限调整。

模型严格加载指定 LingBot-VLA 2.0 权重；B=1、3 张 224² 合成图、10 次 flow 采样，9 层 `[0,4,8,12,16,20,24,28,32]` 挂载 direct TileLang 读，E=32、K=4、D=128、H=256、scale=0.1。TTT 状态随机初始化；无真实机器人反馈和联合训练。模型调用上游 `server.sample_actions_fn` 与 compile 包装。视觉 patch 为等价 linear 改写；独立 profiler 已观察到 FlashAttention 前向 kernel，但 joint attention 仍为 eager，不能说全模型均为 FlashAttention。

| 上限 32，同一进程配对 | GPU-ready 模型 p50 / p95 ms，n=10 | 合成 pipeline p50 / p95 ms，n=5 |
|---|---:|---:|
| 无 hook，前 | 265.06 / 267.56 | 266.82 / 273.66 |
| hook，scale=0 | 264.59 / 271.45 | 未测 |
| hook，scale=0.1 | 730.23 / 743.32 | 727.29 / 742.84 |
| 移除 hook，后 | 267.25 / 278.88 | 271.92 / 273.08 |

pipeline 计 CPU 图像/token processor、H2D、完整模型采样和 D2H；固定噪声 clone 在计时外，不含真实传感器、通信、动作反归一化或执行。每阶段独立预热，pipeline 预热 2 次；所有计时样本 unique-graph 增量为 0。n=5 的 p95 仅是小样本描述，不能可靠评估尾延迟；pipeline 中位数小于 model 中位数来自不同时间窗口的波动，不能解释为预处理有负耗时。

默认 8 的另一轮 pipeline p50 分别为前 277.67、TTT 746.08、后 257.94 ms；32 这一轮分别为 266.82、727.29、271.92 ms。两轮模型基线漂移且样本少，不能将非零路径差的约 18.8 ms 解释为上限调整带来的加速。

## 实际读取及更新诊断

独立诊断开启读取计数，9 层均读取 10 次。正式计时路径关闭计数，单独把 bank 置零与 50 倍初始状态作固定输入比较：输出相对 L2 差 0.03409，大于五次 A/A 相对 L2 最大值 0.004309 的 3 倍，结果有限。50 倍只用于诊断，计时使用原始状态；它证明该测试路径对状态可见，不证明小反馈的动作质量或闭环性能。

采样后一次合成 latent feedback 的 PyTorch 写入 54.75 ms，写入加完整模型采样 758.58 ms，均为单次。9 层 W1/W2 均有非零变化；这不是 TileLang 融合写入的性能，也不是实际机器人反馈。

## 编译与监控审计

默认上限 8 的日志出现 2 条 `hit config.recompile_limit (8)`，涉及按层 guard 的 hook；本轮上限 32 日志该警告 0 条。两轮日志均有 10 条 `Backend compiler exception`，且 JSON 的预热诊断仍显示动态 `nonzero`、数据依赖标量、图像网格处理和部分 Python/函数调用等 graph break。未观察到该上限警告并不证明全部 hook 或整个模型被编译；稳态 unique-graph 增量为 0 也不排除 eager 段。

NVML 每约 2 秒轮询，按 UTC 对照 6 个主要采样窗口（记录的是 poll 开始时间；进程查询紧随其后）：

| 阶段 | 窗口 UTC | 窗口内 poll | GPU0 可见进程 |
|---|---|---:|---|
| 前 baseline 模型 | 03:56:26.385–03:56:29.024 | 1 | 仅 PID 1151454 |
| 前 baseline pipeline | 03:56:29.577–03:56:30.913 | 1 | 仅 PID 1151454 |
| TTT 模型 | 03:57:26.470–03:57:33.797 | 3 | 仅 PID 1151454 |
| TTT pipeline | 03:57:35.254–03:57:38.909 | 2 | 仅 PID 1151454 |
| 后 baseline 模型 | 03:58:10.971–03:58:13.649 | 1 | 仅 PID 1151454 |
| 后 baseline pipeline | 03:58:14.203–03:58:15.563 | 0 | 无窗口内 poll；前后最近 poll 仅 PID 1151454 |

进程显存和持续时间与本次模型一致，但未校准 shell 与 NVML PID 命名空间，不能仅凭 PID 映射断言。轮询有盲区，尤其最后一个 pipeline 窗口完全落在两次 poll 之间，因此无法排除短时并发或其他系统干扰。其他 GPU 的既有进程不等于 GPU0 并发。

原始数据：[JSON](paired-9-direct-limit32.json)、[运行日志](paired-9-direct-limit32.log)、[GPU 监控](gpu-monitor-paired9-direct-limit32.log)、[采样脚本快照](benchmark_lingbot_sampling-limit32.py)、[配对脚本快照](paired_lingbot_sampling-limit32.py)。默认上限对照见[上一轮报告](九层direct合成pipeline配对.md)。
