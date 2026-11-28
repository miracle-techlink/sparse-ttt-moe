# LingBot-VLA 2.0 + Sparse TTT-MoE：端到端总账

本文以现有 LingBot-VLA 2.0 为基线，而不是假设 π0.5 原生包含 MoE。曾在 A100 测到的 5.09 秒结果存在视觉 patch Conv3d 退化，仅作为排障样本；现已接入推理专用的随机 TTT sidecar，并完成 A100 合成采样配对；最新模型级实测和限制见 [结果总览](../reports/lingbot-vla2-flash-2026-11-27/结果总览.md)。以下保留此前的理论推导，区分代码事实、算术数量、假设和实际数据。

## 官方 130 ms 的口径

[官方 README](https://github.com/Robbyant/lingbot-vla-v2/blob/be969b8fd117fb70550c5d4bf4bc328211b5b1b6/README.md#real-robot-deployment)称，使用 `deploy.lingbot_vla_v2_policy` 在 **RTX 4090D** 上进行 **一次含10步去噪的推理调用**约为130 ms。邻近示例启用 `--use_compile --use_length 25`；`use_length` 是动作块使用长度，不是去噪步数。README未完整声明计时边界、输入形状、精度、预热和统计方式，不能断言包含处理、传输或闭环。也不能证明该数字与内部的原版130ms记录一定是同一次测试。

## 上游代码已确认的路径

本地检查官方源码 commit `be969b8fd117fb70550c5d4bf4bc328211b5b1b6`。V2 的动作专家是 36 层；[RoboTwin 示例配置](https://github.com/Robbyant/lingbot-vla-v2/blob/be969b8fd117fb70550c5d4bf4bc328211b5b1b6/configs/vla/robotwin/robotwin.yaml)在全部 36 层启用 token MoE：32 个 routed expert、每 token 选择 4 个，并另有一个 shared expert。类默认 action hidden=768，实际取已加载 checkpoint/config。默认 chunk=50；suffix 拼接一个 state token 和 50 个 action token。不同配置可能不同。

[官方部署入口](https://github.com/Robbyant/lingbot-vla-v2/blob/be969b8fd117fb70550c5d4bf4bc328211b5b1b6/deploy/lingbot_vla_v2_policy.py)显式启用 prefix KV cache；[V2 采样](https://github.com/Robbyant/lingbot-vla-v2/blob/be969b8fd117fb70550c5d4bf4bc328211b5b1b6/lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla_v2.py)先处理一次 prefix、再调用默认 10 次动作 suffix 去噪。这里的 cache 结论适用于该部署路径和配置，不适用于任意变体。

特别注意：[上游 MoE eager 实现](https://github.com/Robbyant/lingbot-vla-v2/blob/be969b8fd117fb70550c5d4bf4bc328211b5b1b6/lingbotvla/models/vla/lingbot_vla/qwen2_action_expert.py)先对所有 32 个专家计算、随后按 top-k 加权；fused 路径才按稀疏实现。配置是 top-4 不代表 eager 实际只算四个专家，benchmark 必须记录实际后端与 fallback。shared expert 也必须计入。

## 基线与新增 TTT 的逻辑工作量

假设 B=1、36 层均 MoE、suffix 长度 Q=51、S=10：

- 原路由 token 次数：`36*10*51 = 18,360`。
- 原 routed expert-token 分派：`36*10*51*4 = 73,440`。
- shared expert 的 token 处理：`36*10*51 = 18,360`。

这些是逻辑分派数量，不是 kernel launch 或实际 FLOPs。eager 路径物理计算量不同；Q、层数和 S 应读取实际运行配置。

以动作 expert 的 36 层中每 4 层插一次 TTT，即 L=9 层为例，S=10，且假设 51 个 suffix token 都执行读取：

- `9*10*51 = 4,590` 个 TTT query／生成 chunk。
- 若 TTT 独立选择 k=2，共 `9,180` 次 TTT expert-query。
- 若每个 query 复用原 top-4 索引并对四个快专家读取，共 `18,360` 次 TTT expert-query；不等于 18,360 个 GPU kernel。

如果只选 50 个 action token，query 为 4,500；如果每个 chunk 共享一个 query 或每条轨迹共享路由，成本不同但模型假设也不同。原 MoE 路由是 token-level，现有 Sparse TTT 原型是 `[B,K]` 单 session 路由，不可直接拿 `[B,51,4]` 展成 51 个独立 session，否则会复制快状态、破坏共享轨迹与写入语义。需要实现基于 `[B,T,K]` 的每 session expert gather、分组计算、重复 expert 的物理反馈聚合和明确的因果写入。

## 两种 MoE 路由方案

**方案 A：已有 MoE 输出加 TTT 残差，复用动作 MoE 路由。** 对选定层保留原 joint attention、routed 和 shared expert，在同一 token 的 top-4 路由结果上额外读取对应 per-session 快状态；尽量共用 dispatch / combine 元数据。原 MoE query 随 action hidden state 和去噪时间改变，因此不能默认 10 步的 token route 相同；真正的物理反馈写入选择、聚合方式与读路由是否一致是待设计的语义。该方案避免第二套读取路由，但引入 TTT 计算、状态和可见通信。

**方案 B：独立 TTT-MoE 路由。** 原 32 选 4 MoE 保持不变；TTT 另有路由和专家，如当前 E=16、k=2 原型。代价包括额外 router/top-k、打包、dispatch 和状态读写，但允许独立表达物理对象／接触，不保证效果优于方案 A。如果替换原 MoE 的一部分而非加残差，必须从成本中扣除被替换的原运算，并另做质量消融。不能混淆方案 A 的 4 个快专家和方案 B 的 2 个快专家，也不能默认训练轨迹语义相同。

## E2E 延迟公式

对缓存启用且单卡串行、无 overlap 的方案：

```
T_plan = T_sensor/preprocess + T_vision+prefix
       + Σ(s=1..S)[T_joint_attention+original_MoE(s)
                    + Σ(l in TTT_layers) ΔT_TTT_read(l,s)]
       + Σ(u=1..U)Σ(l in write_layers) ΔT_TTT_write(l,u)
       + T_action_decode/transport
```

其中 `ΔT_TTT_read` 是在对应 LingBot 实际 suffix 形状下的完整新增墙钟成本，包括 down/up projection、router（若独立）、gather/dispatch、快专家、融合、校验及通信；方案 A 只计实际可共享之后的新增成本。写入必须基于机器人执行后的真实反馈；S 次去噪不能产生 S 次真实写入。一次采样中 fast state 取固定版本；如果异步更新，在真实系统中需确认依赖、状态版本与新鲜度。

相同插层且粗略均匀时 `ΔT ≈ S*L*r + U*L*w`，但仅作为串行预算。假设 L=9、S=10、U=1，假设 `r=0.10ms`/层/步且 `w=0.20ms`/层/反馈，则增加 `9*10*.10+9*1*.20=10.8ms`；假设原始模型是100ms，示例为110.8ms。**所有时间均是假设，不是实测。** 多流和多卡执行需测实际关键路径，且不能机械加各段 p95 或 kernel 服务时间。

当前 [13.13ms](../reports/a100-optimization-2026-11-27/优化报告.md) 是 batch=2 的单个合成 TTT 层 rollout，包含两次反馈更新、四个 flow field、状态初始化与简化头，不是 LingBot 的一次 read，也没有 LingBot 51 token 或 joint attention；不能直接乘90。

## 显存总账

若方案 A 为每个轨迹、每层、每个原 MoE expert 保存两组 FP32 快权重（d×h、h×d），状态为 `8*B*L*E*d*h` 字节。以 B=1、L=9、E=32、d=128、h=256，状态为 `9*8MiB=72MiB`，不含共享 expert 快权重、KV、慢权重、激活和通信缓冲。top-4 并不将容量除以8；51 个 token 的路由可能覆盖很多不同 expert，真实联合覆盖率必须测。

方案 B 沿用 E=16 的同维状态为 `9*4MiB=36MiB/session`。二者含义和路由不同，不能直接视作同质量、同算量对照。若 LingBot hidden=768 而快专家 d=128，按每个 query 做 768→128→768 两次线性映射，计乘加每 token 粗略为 `4*768*128≈0.393 MFLOP`；9层、10步、51个 token 共约1.81 GFLOP，仅是近似计算量，不含实际布局、bias、kernel、参数读、MoE及TTT专家。

## A100 的受限 LingBot 原模型采样实测（发现严重视觉算子退化）

使用服务器上 10000-step checkpoint，官方模型结构严格加载（`strict=True`），单张 A100，batch=1，三张全零 224×224 合成图片、4 个文本 token、55 维状态、50 步动作块、10 次 flow 去噪；BF16，36 层 32 选 4 和共享专家，prefix KV cache 开启，Robby fused MoE，视觉与 joint attention 为 eager、未启用 `torch.compile`。由于服务器没有 FlashAttention，隔离源码对初始化 attention 实现做了 eager 适配；这不是灵波优化栈，也不适合与其训练时延直接比较。首轮采样在计数检查下有 360 次 Robby fused 调用、失败与 fallback 均为 0；之后的计时样本未单独启用该计数。

去掉首次执行和额外 2 次预热，以同一固定噪声分别克隆后执行 10 次，GPU tensor 输入到模型动作 tensor 输出的同步主机墙钟时间 p50 **5091.56 ms**，p95 **5124.03 ms**；输出 `[1,50,55]` 且有限。仅 10 次样本，p95 稳定性不足。这个计时**不含图像 CPU 预处理、H2D、传感器、反归一化和机器人通信**，不是完整机器人闭环 E2E，也不是后续 LingBot + TTT 配对结果。后续排查发现视觉 patch 的 BF16 Conv3d 落入 `aten::slow_conv_dilated3d`，相同形状独立算子耗时约 4.4–4.7 秒；因此 5.09 秒不代表正常 LingBot 部署水平，详见 [卷积审计](../reports/lingbot-vla2-baseline-a100-2026-11-27/conv-audit/报告.md)。没有直接记录此次 prefix 实际 token 总数或显存峰值；不以 209 token 和瞬时显存代替。

[原始计时](../reports/lingbot-vla2-baseline-a100-2026-11-27/timing.json)、[脚本](../reports/lingbot-vla2-baseline-a100-2026-11-27/bench_fixed.py)、[日志](../reports/lingbot-vla2-baseline-a100-2026-11-27/bench-fixed.log)、[eager 适配补丁](../reports/lingbot-vla2-baseline-a100-2026-11-27/eager-attention.patch)。另一次单独的 profiler rollout 导致显著扰动，不能将其分段时长与无 profiler 总时间相加；1.8 GB 轨迹留在服务器独立 probe 目录。该基线只是验证了测量可行性；后续应先对齐用户的 fused attention、compile 与输入配置后重新测基线，再插入 TTT 做受控 A/B。

### 针对 5 秒的实际 checkpoint A/B 排查

发现视觉 patch 卷积退化后，在相同 checkpoint、图片、噪声、GPU 和其他路径不变的同一模型进程中，仅将 patch 的 Conv3d 改成数学等价的展平 `linear`。GPU-ready tensor 到动作输出的同步墙钟结果：原始 Conv3d 前后各三次的 p50 分别为 **5066.48 / 5104.59 ms**；linear 路径预热两次后的十次 p50 为 **644.78 ms**。这证明此次 5 秒中的大部分来自该测试配置的视觉卷积异常。两组对比开始时各一次动作采样共 720 次 Robby fused 调用、0 失败/回退；后续计时没有独立计数。这个修补版仍为 BF16、eager attention、无 compile，只是排障实验，不能视为已复现官方的 130ms 或已验证产品质量。

此次全零图的 patch 输出逐位一致，但完整动作输出在原/改两个各一次的比较中最大差 0.03125、相对 L2 0.00477；没有原始路径 A/A 对照，不能将差异归因于替换，也不能声称全模型等价或机器人质量无损。已保存 [A/B 原始 JSON](../reports/lingbot-vla2-baseline-a100-2026-11-27/vision-ab-result.json)、[脚本](../reports/lingbot-vla2-baseline-a100-2026-11-27/vision_ab_ling.py)和[日志](../reports/lingbot-vla2-baseline-a100-2026-11-27/vision-ab.log)。

## 用已有训练证据，不冒充推理

用户给出的 LingBot 优化记录中 `1.93s/iter` 属于其具体代码版本／数据／并行配置的训练步骤报告，不是一次机器人动作采样。若仅假设允许增加10%的训练时延，预算是约193ms/iter；实际还需在同一机器、数据、卡数、batch、FSDP 分桶、recompute、精度和日志口径下重测。

训练的 flow loss 通常在采样时间点进行一次联合前向，而非训练每步都展开10次推理去噪；真实反馈 U 次的内更新、跨更新的元梯度反向、重算、MoE 路由/专家计算、FSDP通信、optimizer和数据等待另计。训练不使用假设的推理秒数推导。

## 需要完成的真实验证

1. 锁定上游/内部具体 commit、checkpoint、GPU、精度、fused 或 eager MoE、fallback、batch、prefix 长度、action horizon、flow steps 和相机数。用户提供的 `209+51 token` 与 `1.93s/iter` 属其特定 profiling 配置，不能当作所有 checkpoint 的推理默认值；当前仅有公开代码，内部 `infra/optimize` 未验证。
2. 在已测受限基线之外，对齐目标优化栈，以同一 checkpoint/输入测原始 LingBot 的 B=1 观测到动作 E2E p50/p95/p99、prefix、每步 suffix；确认实际 36 层路由/dispatch 与缓存命中。
3. 再在真实模型插入只读、零残差 TTT 或可控旁路，逐层引入 L=0/2/9，测试 51-token routing 与实际 group GEMM；单列原生 MoE-only、共享路由 TTT 和独立路由 TTT，最后加入真实回放 feedback 的写入。此阶段测系统开销而非下游任务效果；不得以随机初始化的输出声称效果不变。
4. 同一请求数据的无 profiler 端到端计时与独立 Nsight 轨迹分开；分解 prefix、joint attention、原 MoE route/dispatch/shared expert、TTT read/write、state gather/scatter、projection、主机同步和通信。记录 GPU HBM、分组 token 数、不同专家联合覆盖率、路由波动、p95/p99、截止期限与输出状态版本。性能数据来自真实执行，不能按逻辑 token-expert 分派或 kernel 累计耗时直接推算。
