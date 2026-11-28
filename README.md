# Sparse TTT-MoE：物理反馈算子原型

**先看 [数学证明与 GDN 对照](docs/数学证明与GDN对照.md)**：了解物理反馈更新、元梯度与 GDN 的对照，以及现有推导的适用范围。首版是研究假设，尚未证明物理任务优于 GDN。

项目按 FLA 风格将数学参考、模型层、后端、测试和 benchmark 分开；并没有修改或依赖 FLA 上游代码，也尚未接入 π0 / GR00T。**没有启动联合预训练。**

## 首版方法

对每个机器人 session 独立维护稀疏路由的两层 tanh 快权重专家。生成动作时只读状态；动作真实执行后，使用观测反馈计算共同的预测误差，对选中的专家做一次梯度下降。精确元梯度模式保留跨更新计算图。不同 session 不共享已更新的快状态，历史数据的慢参数共享。

```text
当前观测 + 历史状态 → 专家读取 → 动作
动作执行 + 真实反馈 → 物理预测误差 → 快权重更新
```

选中专家共同构成预测、共享残差；各自单独计算 MSE 是不同算法。硬 top-k 的选中集合不连续，选中 gate 仅在固定路由区间可微。chunk 端点冻结状态的批量更新与逐事件更新一般不等价。[数学文档](docs/数学证明与GDN对照.md)给出详细定义与局限。

**当前状态接口的使用约束：**一个 `FastState` 固定对应同一组 batch lane 和单条状态演化链；调用方必须把每个 `pending` 交回产生它的同一条状态链，不能重排 lane、跨机器人或跨独立 `initial_state` 提交。现有数字 version 能检查该状态链内的过期和 reset，但不能验证两个独立 state 的身份。`begin_transition` 和 `commit` 之间也必须保持模型慢参数不变；当前没有参数版本检查。校验和提交期间调用方不得在其他线程或 CUDA stream 并发修改状态、pending 或反馈张量；索引有私有快照，但其余事件输入没有。并发 session 管理和参数版本守卫尚未实现。

## 从哪里看代码

| 文件 | 内容 |
|---|---|
| [naive.py](sparse_ttt/ops/sparse_ttt/naive.py) | 解析物理内层梯度、单事件更新、固定专家槽位的冻结状态 chunk 参考 |
| [sparse_ttt_moe.py](sparse_ttt/layers/sparse_ttt_moe.py) | session 状态、路由、动作只读、反馈提交、reset，以及后端选择 |
| [matmul_kernel.py](sparse_ttt/backends/tilelang/matmul_kernel.py) | TileLang batched GEMM 候选 |
| [autograd.py](sparse_ttt/backends/tilelang/autograd.py) | 专家读取和可继续求导的 matmul 反向组合 |
| [route_kernel.py](sparse_ttt/backends/tilelang/route_kernel.py) | FP32 路由投影、top-k / sigmoid 与一次 VJP 候选 |
| [state_io_kernel.py](sparse_ttt/backends/tilelang/state_io_kernel.py) | 按 session 取出/写回快状态及其 VJP 候选 |
| [validation_kernel.py](sparse_ttt/backends/tilelang/validation_kernel.py) | 索引、反馈状态、有效输入的设备端校验候选；严格接口读取状态码 |
| [packing_kernel.py](sparse_ttt/backends/tilelang/packing_kernel.py) | 有效掩码、反馈打包和浮点/索引转换候选 |
| [expert_read_kernel.py](sparse_ttt/backends/tilelang/expert_read_kernel.py) | 专家读取与加权合并候选 |
| [vjp_kernels.py](sparse_ttt/backends/tilelang/vjp_kernels.py) | 物理更新中各算子的一次外层 VJP 候选 |
| [higher_order_kernel.py](sparse_ttt/backends/tilelang/higher_order_kernel.py)、[gated_second_kernel.py](sparse_ttt/backends/tilelang/gated_second_kernel.py)、[backprojection_second.py](sparse_ttt/backends/tilelang/backprojection_second.py) | 二阶 VJP 候选；路由和专家合并的二阶候选位于各自模块 |
| [physical_update.py](sparse_ttt/backends/tilelang/physical_update.py) | 已选专家的解析梯度和更新组合，提供 eager / CPU emulated / TileLang 路径 |
| [gated_loss_kernel.py](sparse_ttt/backends/tilelang/gated_loss_kernel.py)、[physical_backprojection_kernel.py](sparse_ttt/backends/tilelang/physical_backprojection_kernel.py)、[tanh_grad_kernel.py](sparse_ttt/backends/tilelang/tanh_grad_kernel.py)、[pointwise_kernel.py](sparse_ttt/backends/tilelang/pointwise_kernel.py)、[state_update_kernel.py](sparse_ttt/backends/tilelang/state_update_kernel.py) | TileLang 共享预测损失、残差反投影、激活斜率、梯度乘积和选中状态更新候选及其显式 VJP |
| [verify_update.py](benchmarks/verify_update.py) | 已选专家的功能性更新、七类输入 VJP 和方向差分检查 |
| [verify_a100.py](benchmarks/verify_a100.py) | 多事件数值、状态、元梯度与有限差分检查 |
| [profile_a100.py](benchmarks/profile_a100.py) | 合成 online/meta workload 的计时和 trace |
| [A100 全路径验证和 profiling](docs/A100全路径验证.md) | 路由、状态、更新、一次元梯度的运行命令和对照 |

### 当前完成度

- PyTorch 参考有解析内梯度；同精度 eager 路径可对该解析公式求外层 VJP。
- `tilelang_native` 将路由、专家读写、解析物理更新、部分状态与输入校验、反馈打包、掩码和 dtype 转换接入多个 TileLang kernel 候选；内梯度不依赖运行时 `autograd.grad`。这**不是单个融合 kernel，也不是整个机器人模型的纯 TileLang 实现**：严格状态码读取、部分零张量分配与连续化、慢模型头和其余模型计算仍使用 PyTorch。完整状态 scatter 遍历全部专家；安全索引检查在访问前仍需 GPU→CPU 同步；两组快权重现在共用一次严格索引快照和校验。
- `eager_native` 与 `emulated_native` 是新路径的对照。FP16/BF16 BMM 输出升回状态精度再做 tanh，并转回 BMM 精度；此语义与旧 BF16 tanh 路径不保证逐位一致。混合精度解析内梯度是实数更新的近似。候选要求 FP32 路由与状态、FP16/BF16 BMM；固定专家槽位的 chunk 参考不等于已实现任意路由的 chunk kernel。
- CUDA 路径增加了支持再次求导的二阶 VJP 候选；已在 A100 的合成小尺寸用例中编译并验证，继续对部分二阶 VJP 求导（第三阶及以上）会明确报错。`verify_a100.py --check-meta-hvp` 显式测试多事件外层 HVP；不带该参数的默认通过不覆盖 GPU HVP。CPU emulated 的高阶测试不代表 CUDA 高阶通过。top-k 只在固定选择的区间可微；平票时选择编号较小专家，输入要求有限值，验证脚本检查实际后端 logits。
- `emulated` 仅在 CPU 用 PyTorch 模拟同样的自定义 autograd 图；它不调用 TileLang，也不会在 CUDA 上作为隐式 fallback。
- **TileLang 已在 A100 上完成合成编译、数值验证与计时**，见 [验证报告](reports/archive/a100/a100-2026-11-27/验证与Profiling报告.md)；小尺寸结果不能证明生产 kernel 的性能或长轨迹正确性。实现不含分布式训练、真实视觉编码器、机器人数据或动作控制器。

## LingBot-VLA2 模型级采样实验

在 A100 上已对真实 checkpoint 建立受限基线，接入 token 级 TTT sidecar 并测量两层、九层和合成反馈；包含 FlashAttention、编译图断点与输入处理口径。完整结果、数值检查和限制见 [LingBot-VLA2 A100 推理结果](reports/archive/lingbot/lingbot-vla2-flash-2026-11-27/结果总览.md)。这只是随机 TTT 的推理性能实验，没有联合预训练；当前 direct 读取不支持元梯度，反馈写入仍是 PyTorch。

## 最新 A100 优化结果

2026-11-27 在合成单卡工作量上完成边界加载、成对索引校验、物理 mask 融合和转置感知 BMM；完整 110 项测试及两次反馈元梯度 / HVP 对照通过。最终候选在该尺寸仍慢于 eager；独立 A/B、Nsight 和适用范围见 [A100 优化报告](reports/archive/a100/a100-optimization-2026-11-27/优化报告.md)。转置加 cast 融合实验在该配置下变慢，未进入默认路径。没有联合预训练。

## 本地 CPU 检查

安装 Python 3.10+ 和 PyTorch 后，在项目根目录：

```bash
python -m unittest discover -s tests -p 'test_*.py'
python benchmarks/verify_a100.py --device cpu --backend emulated --dtype float64 \
  --events 2 --output reports/cpu-check.json
python benchmarks/verify_update.py --device cpu --backend emulated --dtype float64 \
  --valid mixed --output reports/cpu-update-check.json
python benchmarks/verify_a100.py --device cpu --backend emulated_native --dtype float64 \
  --events 2 --output reports/cpu-native-check.json
```

本机共运行 102 项单元测试：82 项通过、20 项 GPU 测试因无设备跳过。两事件、全部 13 个模型参数的外层 HVP CPU 模拟报告：[FP64](reports/archive/cpu/cpu-native-meta-hvp-fp64.json)、[FP32/BF16](reports/archive/cpu/cpu-native-meta-hvp-fp32-bf16.json)。CPU 模拟只是数学与构图验证，不证明 GPU 正确或高效。

## 文档导航

- [Kernel 逻辑、benchmark 与 profiling](docs/A100全路径验证.md)
- [数学证明与 GDN 对照](docs/数学证明与GDN对照.md)
- [实验记录](docs/实验记录.md)和[原始报告目录](reports/README.md)

## A100 验证与对照

[2026-11-27 连接及前端检查记录](reports/archive/a100/2026-11-27_A100连接检查.md)保留连接前的历史情况；之后的 A100 CUDA 测试结果见 [验证报告](reports/archive/a100/a100-2026-11-27/验证与Profiling报告.md)。

在 A100 机器上安装并固定兼容的驱动、CUDA、PyTorch 和 TileLang；记录环境版本。项目代码本身不会安装 GPU 环境。先运行数值验证：

```bash
nvidia-smi -L
python benchmarks/verify_a100.py --device cuda --backend tilelang_native \
  --dtype float32 --compute-dtype bfloat16 \
  --batch 2 --experts 4 --topk 2 --width 32 --hidden 64 --sensor-dim 8 \
  --events 2 --flow-steps 2 --output reports/a100-verify.json
```

后端失败会报错并返回非零状态，不会静默换成 eager。报告记录 GPU、SM、误差、梯度范数和路由 margin。默认误差阈值只是初始测试参数，需根据目标算子和精度重新确定；长轨迹、真实稀疏路由和机器人闭环仍需后续验证。

在同一命令加 `--check-meta-hvp` 会额外尝试候选的内层与外层高阶 HVP；默认运行不会覆盖它们。也可以执行 `bash benchmarks/run_a100_checks.sh` 运行合成组件测试、数值对照和配对 profiling。脚本会在任何测试失败时停止；已在 A100 上执行，结果见 [验证报告](reports/archive/a100/a100-2026-11-27/验证与Profiling报告.md)。

验证通过后，使用相同输入和配置测 eager / TileLang：

```bash
python benchmarks/profile_a100.py --device cuda --backend eager_native --mode meta \
  --dtype float32 --compute-dtype bfloat16 --batch 2 --experts 16 --topk 2 \
  --width 128 --hidden 256 --sensor-dim 8 --events 2 --flow-steps 4 \
  --warmup 30 --repeat 100 --output reports/a100-eager.json

python benchmarks/profile_a100.py --device cuda --backend tilelang_native --mode meta \
  --dtype float32 --compute-dtype bfloat16 --batch 2 --experts 16 --topk 2 \
  --width 128 --hidden 256 --sensor-dim 8 --events 2 --flow-steps 4 \
  --warmup 30 --repeat 100 --output reports/a100-tilelang.json
```

将 `--mode meta` 改为 `--mode online` 测合成在线读写。`--trace` 可另存 PyTorch profiler trace，`--nvtx` 提供 nsys 范围；插桩测量与无 profiler 的 A/B 分开。脚本是单层合成 workload，并非真实 VLA 训练步耗时。[详细流程](docs/A100全路径验证.md)。

## 授权和来源

本项目包含先前为本研究创建的参考原型及其改写；公式和实现风格参考的上游项目链接见数学文档。使用或复制任何上游代码前，应另行检查该项目及相关文件的许可证。
