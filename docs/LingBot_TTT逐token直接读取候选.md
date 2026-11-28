# LingBot TTT 逐 token 直接读取：候选设计

这是 **已通过有限 GPU 前向验证并接入 LingBot 推理侧路实验** 的候选，不支持训练和元梯度；它不改变首版 gather+BMM 的已测结果。代码 [token_routed_read.py](../sparse_ttt/backends/tilelang/token_routed_read.py)，GPU 数值测试 [test_token_routed_direct.py](../tests/test_token_routed_direct.py)。目标 B=1、T=51、E=32、K=4、D=128、H=256 的三个 PrimFunc 已在 `CUDA_VISIBLE_DEVICES=''` 下对 `sm_80` 离线 lowering，并使用 `enable_device_compile=True` 完成 nvcc 设备编译；此外已在 A100 GPU2 完成有限 GPU 前向验证，具体范围见下文。

## 问题和工作量

当前 `token_read` 的 `[B,T,K]` 动作 MoE 路由会通过 PyTorch advanced indexing 把两个 session bank `[B,E,D,H]` 与 `[B,E,H,D]` 展开成 `[B,T,K,D,H]` 及 `[B,T,K,H,D]`；同一专家被多个 token 命中时权重也重复物化。B1/T51/K4/D128/H256 时，两块 FP32 gather 输出共 51 MiB，之后 BF16 副本再占 25.5 MiB（只算写出的数据，不含其他 buffer）。9 层、10 个去噪步总计 4.48 GiB 的 gather 输出**逻辑写出量**；这不等于实际 GPU HBM traffic、不能单独换算延迟。

## 候选实现

三个独立的 SIMT kernel：

1. 对每个 `(session,token,slot)` 用 `idx[B,T,K]` 直接从 `w1[B,E,D,H]` 读取选中 expert，计算隐藏值 `[B,T,K,H]`，不构建 W1 gather 临时张量。
2. 同理从 `w2[B,E,H,D]` 读取选中状态，计算 `[B,T,K,D]`，不构建 W2 gather 临时张量。
3. 用相同门值在 FP32 对 K 个专家结果加权求和。

保留参考的混合精度顺序：query 和 FP32 master 权重先各舍入到 BF16，首乘积 FP32 累积并舍入为 BF16，再以 FP32 tanh 后存 BF16；第二次乘积 FP32 累积后再舍入 BF16，最后门权与求和为 FP32。SIMT 的求和顺序与 tensor-core GEMM 不同，只能在指定误差阈值下对照，不能承诺逐位一致。当前每个输出通道以 serial 维度循环累积，使用 CUDA core 而非 tensor-core，寄存器、线程利用率和访存重复可能导致 **更慢**；需要实测。

## 安全与语义

session 是 bank 第一维，token 不复制 session 状态；一个 expert 可被多个 token 命中。未选中专家的 NaN 不应污染结果，选中专家的 NaN 即使 gate 为0也按参考传播。读取不写 bank，采样快状态快照在整个读期间不能被并发原地改动；异步反馈提交需要明确版本和 stream 生命周期。

默认在 GPU 异步校验 route 范围，kernel 内另有越界 guard 以防越界读；失败的 CUDA 异步断言可能使 CUDA context 不可用。`trusted_route=True` 仅适用于同一 CUDA stream 内由相同 E 产生、未经外部篡改的 top-k 结果，禁止用于不受信的路线。CPU 不做隐式 fallback。相同 token 中重复索引会按位置求和，原 top-k 默认不重复。query/gate/state 的训练梯度不支持，不得用于元训练。

融合复用原 LingBot 路由之前，应由 MoE forward 在其确切选择后直接公开索引、经原 dtype 舍入和缩放的 gate（及可用分桶元数据），避免 hook 从 logits 重算。它会改变接口、编译图和可能的梯度边界，必须保持校正 bias、tie、训练/推理路由语义；不能视为零成本。当前候选完全未修改官方 MoE，也未消除 `F.linear` down/up projection。

## GPU2 的有限数值验证

在 GPU2 空闲时，通过先创建 CUDA 上下文并校准容器 PID 与 NVML PID，再监测额外的 GPU2 进程；本次运行期间未检测到其他 GPU2 进程。此前的 watchdog 将自身误判为其他进程，早期测试没有产生结论。

A100 实卡编译并执行 4 项小形状前向测试，均通过：不整齐维度、两个 session、跨 token 重复 expert、int32/int64 route、FP32/BF16 query/gate、未选 NaN 不污染、选中 NaN 传播、状态不变、训练梯度模式拒绝。目标 B1/T51/E32/K4/D128/H256 以 BF16 query/gate 和 FP32 bank 对照同尺寸 PyTorch `token_read`：最大绝对差 `2.03e-5`、相对 L2 `3.44e-5`、cosine `1.0`，输出 `[1,51,128]`。

相同输入、3 次预热、10 次同步主机墙钟的单次粗测：direct p50 `0.0696 ms`，PyTorch gather+BMM p50 `0.3435 ms`。本结果只用于指示潜力：不是多轮稳定性能评估，没有核验其他卡功耗/互联干扰，也不是端到端；对照是 `backend='torch'`，不是目前 LingBot 插件使用的 `backend='tilelang'`。direct 使用内部 top-k 产生的 `trusted_route=True`（不含额外 GPU 异步 route 校验），不同输入或编译器可能改变数值和性能；训练、元梯度、长轨迹未测试。[日志](../reports/lingbot-vla2-direct-token-gpu2/gpu2-numeric-attempt4.log)、[目标尺寸原始结果](../reports/lingbot-vla2-direct-token-gpu2/gpu2-target-attempt4.json)与[运行脚本](../reports/lingbot-vla2-direct-token-gpu2/direct_token_validated_runner.py)。

### 与现有 TileLang 路径的三方单轮对照

在相同 B1/T51/E32/K4/D128/H256、BF16 q/gates 和 FP32 bank 下，同一输入、3 个实现各预热 5 次后进行连续 15 次同步墙钟测量。对 PyTorch reference，现有 TileLang gather+BMM 在该输入逐位相同；direct max_abs=1.317e-5、relative L2=2.713e-5、cosine=0.99999994，均通过逐元素阈值。p50 分别为 PyTorch `0.3524 ms`、现有 TileLang `0.3955 ms`、direct `0.0907 ms`；p95 分别为 `0.3688/0.4045/0.1106 ms`。GPU2 以已校准的 NVML PID 监控，本次未检测额外进程；设备已释放。

[三路原始样本](../reports/lingbot-vla2-direct-token-gpu2/gpu2-threeway-attempt5.json)及[脚本](../reports/lingbot-vla2-direct-token-gpu2/direct_token_three_way.py)。这是单次顺序微测，direct 使用 `trusted_route=True` 跳过 GPU 路由校验，未考虑 LingBot 模型路由、down/up 投影、分层融合、反馈写入、跨 GPU、元梯度或任务精度；不能将比例直接乘层数作为真实 E2E 结论。显式读 kernel 的 SIMT 在其他维度可能变慢，仍需要多配置、顺序交替 A/B 和真实模型联测。

## GPU 解禁后的验证

已完成上述有限前向及三路单轮微测；下一步须独立验证非法 route 报错、更多尺度、peak memory、kernel launch 和 Nsight HBM 指标，再进行多轮 A/B。单次结果不能外推整机模型。

如果 SIMT 不能盈利，优先考虑基于 LingBot 已分桶 token 的 expert-major grouped GEMM，对同 `(session,expert)` 用多 token tile 复用一份权重。要保留两个 session 的隔离、token顺序、无丢弃/无容量溢出，以及 BF16 每个阶段的舍入；必要时将 bank 的 BF16 阴影副本放在 update 阶段生成并随版本原子提交。阴影每 session/层还要加 4 MiB（E32/D128/H256）；与 FP32 master 保持一致需要处理并发、reset、反馈失败和训练语义。该下一代方案尚未实现。

## LingBot 模型级试验

本候选已通过 `T=51` hook 实卡 smoke，并以 `backend=tilelang_direct` 接入独立 LingBot 侧路。九层真实模型合成采样的同进程夹心结果见 [direct 配对报告](../reports/lingbot-vla2-flash-2026-11-27/九层TTT直接bank配对初测.md)。实验仅用于推理成本和状态路径验证，不证明训练、元梯度或机器人任务质量。
