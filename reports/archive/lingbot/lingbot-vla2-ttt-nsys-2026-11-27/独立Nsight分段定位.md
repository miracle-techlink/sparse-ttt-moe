# LingBot 九层 TTT：独立 Nsight 分段定位

这是**单独的插桩诊断**，不能用来代替无 profiler 的夹心 E2E 计时。与已测九层配置一致：同一 10000-step checkpoint，A100、B1、3×224 合成图、BF16、10 次去噪、36层 fused MoE、九层 `[0,4,...,32]` TTT direct bank、视觉 linear 适配、vision FA2 配置、joint eager 和 deploy compile 入口。另一个进程以相同配置采集无 TTT 对照。均 warmup 3 次，使用 CUDA profiler capture range 仅采集随后的 2 次完整采样，不含模型加载及热身。

分段使用 [独立 sidecar 插桩](../../../../benchmarks/lingbot_ttt_trace_plugin.py) 加 NVTX，并刻意用 `torch._dynamo.disable` 使 hook 保留可观察的 Python 分段；因此它**改变编译图和调度**，不能与未插桩路径作精确性能归因。nSys 实测插桩下 baseline 393/410ms、TTT 840/838ms，并非正式性能数字；真实无 profiler 夹心见 [九层重编译上限消融](../lingbot-vla2-flash-2026-11-27/九层direct重编译上限消融.md)。

以 CUDA API 发射开始时间、进程和 NVTX 范围关联 GPU kernel。两个采样中四种范围均出现180次，即2×9层×10步。

| 每一次 TTT read 的区间 | 区间数 | 区间内CUDA kernel launch / 次 | CPU区间中位数 | 两次采样中对应 GPU kernel 服务时间总和 |
|---|---:|---:|---:|---:|
| 原 MoE logits 重算路由 | 180 | 10 | 0.219 ms | 8.420 ms |
| down projection | 180 | 1 | 0.040 ms | 1.517 ms |
| 直接 bank TTT read | 180 | 3 | 0.139 ms | 7.566 ms |
| up projection + residual add | 180 | 4 | 0.113 ms | 2.356 ms |

此四段没有观察到 CUDA stream/device synchronize 调用；总 GPU kernel 服务时间19.86ms／两次采样。该总数不是GPU关键路径（可能与 CPU、其他 kernel/stream 重叠），也不能从模型端到端增量中直接相减。CPU范围含enqueue及等待且受NVTX和图断开扰动，不能直接加GPU服务时间或当未插桩p50。

该 trace 确认本实现重算路由会引入每次约10个 kernel launch，值得以复用真实MoE indices/gates做受控消融；直接 TTT 三个kernel与两次投影、residual加法也是明确可见的独立任务。但 trace 不能证明哪一项独自造成了全部~463ms E2E增量；需要只修改某一项的非 profiler 同进程配对和状态正确性回归。基线也已有大量API launch，TTT 强制图断开导致全模型图结构变化，不应直接把两个进程的 API 总量差归因于某个组件。

来源：[逐段原始结果](nvtx-analysis.json)、[TTT CUDA API](ttt-stats_cuda_api_sum.csv)、[TTT GPU kernel](ttt-stats_cuda_gpu_kern_sum.csv)、[TTT NVTX](ttt-stats_nvtx_sum.csv)、[baseline CUDA API](baseline-stats_cuda_api_sum.csv)、[TTT trace](ttt.nsys-rep)、[baseline trace](baseline.nsys-rep)、[分析脚本](../../../../benchmarks/analyze_lingbot_ttt_trace.py)。总路径只记录 GPU-ready tensor 到 GPU结果；无真实传感器、机器人通信或训练。TTT 仍是随机权重，不作为机器人质量证据。

## 范围内外配对分析（两次采样各自合计）

将 GPU kernel 按对应 runtime launch 发起时间归属到四种TTT NVTX范围，未落入范围的均记为“范围外”（见 [逐名差异](之外内对照.txt)、[脚本](../../../../benchmarks/compare_lingbot_nsys_outside.py)）。仅在本次插桩条件下：

| 指标 | baseline | TTT trace |
|---|---:|---:|
| 全部 kernel 数 | 33,186 | 42,726 |
| 其中四个TTT NVTX范围内 | 0 | 3,240 |
| 范围外 kernel | 33,186 | 39,486 |
| 范围外 GPU kernel 服务时间求和 | 261.13 ms | 297.85 ms |
| 范围外 CUDA runtime API 主机时长求和 | 177.50 ms | 243.08 ms |
| 范围外 MoE gate/up grouped kernel | 720 | 720 |
| 范围外 MoE down grouped kernel | 720 | 720 |
| 范围外 `flash::` kernel | 48 | 48 |
| 范围外 direct-copy kernel（按名称匹配） | 1,044 | 3,204 |

部分原模型 kernel 名称/计数变化：某 fused softmax Triton kernel 72→792 次，某克隆/expand kernel 144→1584 次，某 BF16 GEMM 名称由2304次降至144次、对应另一个含relu名称的BF16 GEMM由4次升至2164次；按名称不能单独确定每一个的模块和数学功能。上述指标支持在**本次强制禁用 hook 编译的插桩实现**中原有执行图/融合情况发生显著变化，插入 sidecar 影响超出了四个显式 TTT 范围；然而 baseline 和 TTT 是独立进程，TTT 插桩额外强制 graph break，不能将这些变化全部归到未插桩的生产路径，也不能仅以 kernel 名断定具体源码。MoE两个已命名 grouped kernel 和 Flash kernel 的调用数本次保持不变，并不意味着原 MoE/attention 的其他操作或成本没有变化。

`runtime_cpu_ms` 是当前被捕获的 CUDA runtime/driver API 在各线程的调用时长总和，可能并行、阻塞或与 GPU 计算重叠，不是 Python全量主机时长、不是端到端或关键路径；GPU kernel 服务时间求和有同样重叠限制。因线程归属和时序采用“发射开始落在NVTX范围内”，异步 kernel 可能在范围结束后运行，`outside` 是上述操作性定义。对两次采样整体数字未扣除其他事件，此 trace 已仅在采样期间捕获，不包含初次编译及 warmup。
