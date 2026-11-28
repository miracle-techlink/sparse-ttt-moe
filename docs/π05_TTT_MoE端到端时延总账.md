# π0.5 + Sparse TTT-MoE：端到端与采样时延总账

本文给出架构假设、成本公式和测量方案；目前尚未将本算子接入 π0.5，也没有真实 π0.5 + TTT 端到端时延数据。原生 π0.5 使用 dense Gemma action expert，文中的 MoE 是待实验的扩展，不能当成原模型已有功能。

## 计算路径

[openpi 官方推理代码](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py)先计算观测的视觉／语言 prefix 并构造 KV cache，再使用缓存和 action suffix 循环执行 flow 采样；默认 `num_steps=10`。采样步 S 与动作 chunk 长度 H 是不同的维度。prefix 在每次新计划中执行一次，动作 suffix 每个采样步执行一次。

假设 TTT 层作为额外模块插入，设 prefix 中插入层集合为 I_p，action suffix 中插入集合为 I_a，每次生成动作前要处理 U 个已到达的真实反馈。单 GPU、串行且没有重叠时：

```
T_plan = T_observation + T_vision+prefix_base
       + Σ_{l∈I_p} R_prefix(l)
       + Σ_{s=1..S} [ T_action_base(s) + Σ_{l∈I_a} R_action(l,s) ]
       + Σ_{u=1..U} Σ_{l∈I_write} W(l,u)
       + T_output
```

`R` 是单层完整读取增加的墙钟时间，口径包括投影、路由、状态检查／读取、expert、融合及与基线相比新增的开销；`W` 是一次真实反馈写入的增量。实际异步和 overlap 只能计关键路径，不能机械相加 kernel 服务时间或各部分的 p95。如果以 TTT 替换原层或改变 MoE，本式需要扣除被替代计算；没有独立 MoE 路由时也不能再重复加一份普通 MoE 路由。

同层时间近似一致且写入均在关键路径时，可得 `ΔT ≈ Lp*r_p + S*La*r_a + U*Lw*w`。这一近似不能把独立 kernel 延迟简单当成集成网络中的增量，也没有包含并行通信。只在真实反馈到达并被采用时更新 W；flow 去噪是对同一动作 chunk 的多次数值计算，不产生真实物理反馈。若每次采样冻结一个状态快照，则写入在本次采样前或之后进行，具体取决于反馈的时序和模型语义。

动作 query 如随当前噪声动作和时间变化，其 TTT read 不能在 S 步中直接复用；如果 router 只依赖固定观测，可在状态版本固定时复用其路由结果与选中状态，但必须验证路由及缓存失效语义。若将 TTT 放在 prefix、更新快状态又改变 prefix 输出，则相关层及后续 prefix KV 可能需要重新计算。异步更新跨越一次采样会引入状态新鲜度与一致性取舍，不能免费假设获得最新状态。

## 仅为说明的数字

[NVIDIA 的 π0.5 实现说明](https://nvidia.github.io/TensorRT-Edge-LLM/developer_guide/models/pi05.html)给出动作专家 18 层。若取 5 层、S=10、每次生成前需要处理 U=1 个反馈，串行情况下有 50 次 TTT 层读取和 5 次写入。假设每层每采样步完整读取增量 0.10 ms、每层每次写入 0.50 ms，则 `ΔT = 5*10*0.10 + 5*0.50 = 7.5 ms`。如果基线假定为 100 ms 则合成总数为 107.5 ms。这些数字**只是演示，不是测量结果**。层读取以整个真实 action token 序列及所需路由／投影为单位，而不是一个 token 或单个 kernel。

假设 H=50 个动作 token，每个 token 每个层读取独立 query，5 层、10 采样步共 2500 个 query；若每个 query top-k=2 则 5000 次专家评估，但实现可分组批处理，这不等于 5000 次 kernel launch。若 query 先按 chunk 池化、或仅部分 token 触发，读取次数会改变模型，需单列对照。对于两层 MLP 快权重，单 query 粗略前向 FLOPs 是 `4*k*d*h`（乘加算 2 FLOPs），不含路由、非线性、搬运、投影或通信。d=128、h=256、k=2 时约 0.262 MFLOP/query；2500 个 query 约 0.655 GFLOP。它只是计算量，不能用 GPU 峰值直接推算延迟。1024 维 action hidden 接入 128 维快专家还需要实际测量 down/up 投影。

## 现有 13.13 ms 的口径

[现有报告](../reports/a100-optimization-2026-11-27/优化报告.md)中的 13.13 ms 是 B=2 的单个独立合成 rollout，包含初始化、两个物理事件更新、四次 flow field、路由、检查和简化动作头；没有图像编码、π0.5 attention、50 token action suffix 或分布式 MoE。因此不能把它当成单层单次 read，也不能乘 5 层和 10 次采样。

## 状态、MoE 与控制预算

对 B 个独立 session、L_t 个独立层、E 个专家，两个 FP32 快权重分别为 d×h 和 h×d：状态本体 `M_state = 8*B*L_t*E*d*h` 字节，不含缓存、慢权重、激活和优化器。以 B=1、L_t=5、E=16、d=128、h=256 为例为 20 MiB；top-k=2 只限制活动专家，并不自动减少 16 个专家的状态容量。当前实现包含完整状态 scatter，其流量仍与 E 有关。多卡还需要计 expert dispatch/combine、状态所属位置、链路和拥塞，测量关键路径以及吞吐，不能把通信与计算总服务时间机械相加。

建议分别量：观测到首个可执行动作的 p50/p95/p99；稳定运行的 plans/s、反馈队列和动作新鲜度；机器人成功率。每次实际执行 H_exec 个动作、控制频率 f Hz，非重叠同步的下一次计划预算近似 H_exec/f 秒。允许异步时，需要额外验证动作队列耗尽、输入／状态过期和 deadline miss；单纯报告平均模型吞吐不够。

## 训练总账

[官方训练实现](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/pi0.py)为 flow matching 随机抽取时间，计算一次 joint prefix/suffix 前向和损失；训练 step 通常不应乘推理 S。实际展开 U 个带反馈事件的 TTT 元训练另计：数据等待、前向、内更新、穿过更新的外层反向、激活重算、FSDP/MoE 可见通信、optimizer 和 checkpoint。并行重叠仍以实际墙钟关键路径为准。

## 端到端测量矩阵

1. 同一 checkpoint、输入、精度、硬件、动作 horizon、S 和执行后端：原始 dense π0.5；改为 MoE 但不加 TTT；MoE 加 0/2/5/9 层 TTT；有必要时加 dense TTT、GDN 同预算对照。改变模型参数或路由时应明确差异。
2. 单卡在线先以 B=1 测真实 token shape，控制 S=1/4/10、H、写入频率及 router context-only / action-dependent；同一数据回放实际有效反馈。单测完整的 prefix、每次 suffix、TTT 完整 read/write、state gather/scatter、projection 和安全检查。
3. 无 profiler 在热身后独立测 E2E 的 p50/p95/p99 和真实动作反应时间；另做短 Nsight trace 查异步关键路径、MoE token 分布、同步、通信和内存，避免用 profiler 下时间当无 profiler 结果。
4. 不同插入比例与采样步数必须同时比较动作质量、机器人成功率、状态新鲜度和 deadline miss；只报告加速比不足以判断控制效果。
