# A100 验证和 Profiling

这个计划针对独立 Sparse TTT-MoE 原型，不包含模型预训练、真实机器人数据加载或 VLA 集成。实际合成验证结果见 [A100 验证报告](../reports/a100-2026-11-27/验证与Profiling报告.md)；下面保留实验计划，不能直接视作结果。

## 先验数值，再测速度

1. 固定版本：GPU 型号/SM、driver、CUDA、PyTorch、TileLang、git 版本与完整命令；确认 GPU 真的是 A100（SM80）。
2. 精度分层：FP64 PyTorch 与有限差分用于验证数学；FP32 状态 + BF16 专家计算的 PyTorch 与相同精度 TileLang 用于检查实现。不要用低精度和 FP64 的差额单独断定 kernel 错误。
3. 比较前向预测、联合 loss、快权重更新、内层梯度、至少两次事件后的状态、outer meta-gradient、因果和状态隔离。除逐元素误差，记录相对 L2、cosine 与梯度范数；接近零范数用绝对误差。FP64 检查混合参数方向的有限差分；top-k 边界 margin 太小或索引不一致的样例单独标记。
4. 检查 invalid / NaN mask、重复与过期反馈、reset、不同 session 同专家编号不共享状态，确认 flow 多步读取无写入。测试事件级逐次更新；未来新增 chunk 冻结更新时分别验证其数学定义，只有 chunk=1 才要求与逐事件一致。
5. 验证通过后才计时。原始 TileLang 只保证有调用路径，不以 import、编译或一次 forward 成功代替上述检查。

当前脚本已比较合成任务中全部模型参数的外层梯度，并检查各次写入及最终动作读取的路由。脚本里的 FP64 有限差分目前只测 `W0_1` 的一个方向；上面列出的其他混合参数有限差分属于待扩展覆盖，不应理解为已经完成。

**新增选中专家更新验证入口：**`benchmarks/verify_update.py` 单独覆盖函数式单次更新（已选择专家槽位，不含 router/scatter）。它对更新后的两组权重、prediction、loss 和 `q/w1/w2/gates/head/bias/lr` 的 VJP 做对比；独立 FP64 PyTorch oracle 对七类变量分别做一个方向的中心有限差分。`--valid mixed/all/none` 测混合、全有效和全部无效反馈。`none` 不是空专家路由：当前算子要求 K>0，空专家路由不受支持。对应 CPU 测试额外检查共享残差跨专家耦合与真实 target 停止梯度。单方向检查并不覆盖所有方向，目标量纲、更多形状及长序列仍需额外验证。

这个入口的 eager 对照与新更新算子逐次矩阵乘法 cast 边界一致；不能把旧层的 BF16 计算路径当作同舍入基准。手写的混合精度解析内梯度是实数梯度的数值近似，经过量化后不应简单等同于混合精度前向的自动微分梯度，需同时记录误差与稳定性。

共享预测/loss 的 TileLang 候选目前使用每 session 串行累加，一次外层 VJP 的独立 TileLang 候选会重算预测；二者仍需在 A100 扫描更大维度与不同数值幅度，分别比较预测、loss 和 VJP。该 kernel 以可验证性为首要目标，不应预设比 eager 快。

```bash
# CPU 数学图冒烟；emulated 不是 GPU
python benchmarks/verify_update.py --device cpu --backend emulated --dtype float64 --valid mixed
python benchmarks/verify_update.py --device cpu --backend emulated --dtype float32 --compute-dtype bfloat16 --valid none

# A100；数值对照通过后脚本记录单次选中专家更新 + VJP 的 host wall time
python benchmarks/verify_update.py --device cuda --backend tilelang --dtype float32 --compute-dtype bfloat16 --valid mixed --warmup 30 --repeat 100 --output reports/update-tilelang.json
python benchmarks/verify_update.py --device cuda --backend eager --dtype float32 --compute-dtype bfloat16 --valid mixed --warmup 30 --repeat 100 --output reports/update-eager.json
```

默认形状为 `B=3,K=2,D=7,H=9,P=5`，用于尾 tile 检查，不代表实际负载；可用 `--batch/--experts/--width/--hidden/--sensor-dim` 修改，其中 experts 表示已选中专家数。`--valid none` 必须单独运行。更新入口计时包含所选后端的 PyTorch 调度、同步及更新 VJP，排除设备初始化，默认只报告 host P50/P95，非完整 kernel 分解、真实机器人交互或训练 step time。只在数值检查通过后计时；需扩展 shape、CUDA event、nsys trace、实际动态路由等才能作为性能结论。

## 对照与测试矩阵

所有 A/B 使用相同权重、输入、top-k、事件数、dtype、计算路径与随机种子；记录路由结果。先验证代表性小形状，再根据实际机器人 token/feedback 频率扩展；以下只是初始扫参，不是宣称覆盖真实负载：

| 维度 | 候选 |
|---|---|
| GPU | A100（必测）；H20 后续独立测试，不能把 A100 结果视作 H20 结果 |
| session B | 1、2、4、8 |
| 专家 E / 选中 k | E=4、16、64；k=1、2、4，满足 k≤E |
| 专家维度 d / h | 32/64 起步，再扫 128/256 等候选 |
| 连续事件数 | 1、2、8；控制反馈到达与事件顺序 |
| 路由分布 | 均匀、热点、长尾；记录每 `(session, expert)` 的 token 数和 padding |
| 精度 | FP64 CPU 数学参考；FP32 参考；FP32 状态 + BF16 专家计算候选 |

真实设备实验另记录每物理秒反馈数、action chunk 长度、去噪步数、传感频率、末尾批次与 episode 长度分布。内存同时报告总快状态、激活、保存的元梯度图与峰值 allocated/reserved；top-k 减少激活计算并不自动减少全部 E 个专家状态的存储。

## 分解 profiling 与端到端

按物理事件测 `router/topk → gather/pack → expert read → physical loss/inner gradient → update/scatter → outer backward`。可用 PyTorch profiler 与 nsys/NVTX 查 CPU 同步、kernel launch、内存复制、矩阵乘法和 GPU 空隙；profile trace 和插桩开销独立保存，不用于宣称真实步耗时。对 padding/contiguous 拷贝、路由排序、dtype cast 和状态写入单独统计。

无 profiler 的受控 A/B 同时报告：首次调用/编译、预热后 synchronized host wall time、CUDA event 时间、P50/P95/P99、峰值显存和实际反馈到新状态可读延迟。CUDA event 与 host wall time来自不同计时循环，不能相加。GPU 侧 kernel 累计时长也不等于端到端节省；有 overlap 时尤其如此。关闭 trace 后配对复测，不把不同实验窗口或不同输入长度的差额归因为某个优化。

当前 `benchmarks/profile_a100.py` 是合成单层 workload，不含真实模型视觉塔、dataloader、optimizer、FSDP 或 NCCL，不能称为 VLA 训练 step time。其范围分解粒度以实际 trace 标记为准，无法由单个聚合范围推断所有子算子时间。未来每次加入 kernel 优化时应补对应范围和数值对照。

## 目标设备上运行

从项目根目录执行 `python benchmarks/verify_a100.py --help` 和 `python benchmarks/profile_a100.py --help` 查看脚本实际参数。确认环境中的驱动、PyTorch、CUDA、TileLang 版本兼容并记录锁定版本后，再分别执行验证、eager profiling、TileLang profiling；不要静默回退后把 eager 数字当作 TileLang。完整命令在根目录 README。仅当数值检查通过，且报告实际设备为 A100，才可称为 A100 验证；优化收益需重复配对测量。
