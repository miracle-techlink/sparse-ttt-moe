# 九层可微 LingBot 反馈：Nsight 定位与 MoE 候选

2026-11-28，A100 80GB。这里的 Nsight trace 与微基准分别运行，均不作为真实机器人闭环或任务质量结果。模型 trace 使用隔离 checkout、真实 LingBot checkpoint、动作侧九层 TTT、RH20T 样本的诊断性映射；该输入未验证 checkpoint 归一化及动作—反馈因果对齐。参考路径禁用 fused MoE，改用可二阶微分的 PyTorch 专家循环，prefix 已缓存并冻结。没有训练或写 checkpoint。

## 一次预热后的反馈事件：Nsight

NVTX 插桩版本只 capture 一次显式反馈，包括 `predict_velocity`、末端物理 loss 和一次对快状态求梯度及更新。capture 不含采样、外层元梯度、图像解码及 prefix 计算。插桩扰动调度，以下时间仅用于定位，不可替代正式无 profiler 的样本。各 NVTX 范围互相嵌套，**不能相加**；GPU kernel 服务时间可以重叠，不是总关键路径。

| NVTX 范围 | 次数 | 主机区间总时长 ms | 同进程所有线程的 GPU kernel 数 | GPU kernel 服务时间总和 ms |
|---|---:|---:|---:|---:|
| 整个 feedback event | 1 | 552.68 | 24,799 | 105.25 |
| velocity forward | 1 | 294.85 | 12,079 | 51.02 |
| 其中 36 个 MoE block forward | 36 | 197.09 | 9,261 | 34.50 |
| 其中 eager expert 循环 | 36 | 178.18 | 8,541 | 30.74 |
| TTT bank gather | 9 | 4.62 | 36 | 1.31 |
| TTT 第一乘法 + tanh | 9 | 3.75 | 27 | 0.60 |
| TTT 第二乘法 + 合并 | 9 | 1.17 | 36 | 0.32 |
| 物理反馈 loss | 1 | 0.84 | 28 | 0.10 |
| 内层 backward + 更新 | 1 | 253.71 | 12,692 | 54.12 |

在 36 个 expert 循环范围中，恰好看到 **1,152 次** `cudaStreamSynchronize` 和 1,152 次 `cub::DeviceSelect::Flagged`（36 层 × 32 专家）。对应源码每个专家调用一次 `nonzero()` 并分组，支持将重复路由/host同步列为该 eager 参考的首要优化目标；同步 runtime API 自身 host 时长之和不是整个等待成本，不能拿来直接推算 E2E 收益。

分析脚本同时提供 NVTX 原线程和同进程全部线程两种归属。PyTorch 内层反向的大部分 CUDA API 从 autograd worker 发射：只统计 NVTX 原线程会严重漏算（约 37 次 kernel，而同进程时间窗有 12,692 次）。同进程全部线程按 API 发射时间归属，可能包括该时间窗进程内其他工作，且 kernel 可异步重叠。

每层 TTT 读取 `B=1,T=51,K=4,D=128,H=256` 时，两个 FP32 权重 gather 的名义输出共约 **51 MiB/层**；九层合计约 **459 MiB**，是分配 / 数据量估算，不是测得 HBM 读写带宽或可直接叠加的峰值显存。实现反向可能保留这些中间量，值得单独做无 per-token 权重物化的读写 kernel；本 trace 中 gather 仅占上表所示的 NVTX 范围，不能据此声称它造成了全部 backward 时间。

查看 [Nsight 报告](nine-feedback.nsys-rep)、[逐范围结构化结果](nine-feedback-analysis.json)、[运行日志](nsys-run.log)、[GPU6 进程轮询](gpu6-nsys-monitor.log)、[范围代码](../../benchmarks/lingbot_e2e_trace_ranges.py)、[生成器](../../benchmarks/make_lingbot_e2e_trace.py)和[分析脚本](../../benchmarks/analyze_lingbot_e2e_trace.py)。GPU 监控约一秒轮询，仅能确认采样点看到的进程，无法排除短暂并发。

## 全专家 batched GEMM 候选：单 MoE，受控对照

候选对 E=32 的全部专家做 batched GEMM，用实际 top-4 路由 mask 在**matmul 前**屏蔽未选 token，保持 gate 在 down 投影之前及 FP32 最终求和。它避免逐专家 `nonzero()` / host同步，但专家 GEMM 计算量约为 top-4 的 8 倍，不是稀疏 kernel，也增加激活显存。运行在 A100 GPU6，随机合成 BF16 权重，T=51、D=768、H=512；三个独立模式各 warmup 3 次，同一输入 AB/BA 各 10 次、同步 host 墙钟。

| 工作量 | 原 routed eager p50 / p95 ms | 全专家、预验证权重 p50 / p95 ms | 预验证的增量峰值显存 |
|---|---:|---:|---:|
| forward | 6.929 / 7.902 | 0.298 / 0.324 | 15.19 MiB |
| forward + VJP | 17.238 / 17.738 | 0.910 / 1.043 | 18.42 MiB |
| forward + VJP + HVP | 34.942 / 36.881 | 1.808 / 1.936 | 28.00 MiB |

上述增量峰值是该次基准相对其自身运行前 `memory_allocated` 的变化，单 block、单 GPU，与整模显存不能简单相乘。已验证但可能更新的权重不能继续沿用预验证结论。**默认严格路径**每次验证所有专家权重有限（含一次 host 可见同步）；另一组 AB/BA 中 forward / VJP / HVP p50 分别为 0.711 / 1.141 / 1.958 ms，对应的预验证路径为 0.279 / 0.738 / 1.564 ms；严格检查峰值增量约 60 MiB。这两组时间是各自配对实验，不应直接相减后当作跨运行精确因果收益。

数值上，候选相对 routed eager：输出 relative L2 3.76e-4，hidden VJP 2.87e-3，hidden HVP 3.00e-3，gate HVP 2.50e-4。BF16 forward 及其 autograd 是量化与转换梯度，不是逐位等价；评估阈值须结合全模型确定。三个输入异常测试在单 block 中验证 NaN、Inf 和极大有限 query 的有限性模式与参考一致、其他 token 的输出及梯度未污染；未选专家含 NaN 权重时，默认严格模式明确拒绝。

`finite_weights_validated=True` 仅允许调用方对**同一组未变化权重**事先完成有限值检查后使用；检查成本不在该路径的计时内。若权重发生更新、加载或其他原位修改，必须重新验证。此候选尚未进行全模型精度或速度验证，且 runtime AB/BA 测试时可能与 GPU5 任务并发，采样监控无法排除短时干扰。

复现与证据：[安全版数值与全部样本](moe-all-experts-safe.json)、[日志](moe-all-experts-safe.log)、[GPU6 轮询](gpu6-moe-safe-monitor.log)、[候选代码](../../benchmarks/moe_all_experts_candidate.py)、[微基准](../../benchmarks/benchmark_moe_all_experts_candidate.py)。
