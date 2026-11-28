# A100 合成验证与 profiling（2026-11-27）

## 环境与范围

A100-SXM4-80GB，单卡 GPU 0；Python 3.12，PyTorch 2.9.0+cu128，TileLang 0.1.15，nvcc 12.9，Nsight Systems 2025.1.3。服务器 `robottt` 环境只读复用；项目独立虚拟环境和缓存放在 `/home/liuyue/sparse-ttt-a100-20261127-ytSeTg`。GPU 0 检查时空闲。本报告仅覆盖合成测试，没有训练 VLA、读取机器人数据或进行联合预训练。

## 编译与数值正确性

- 初次完整测试发现 1 项失败及 5 项错误：TileLang 多输出返回 list，多个 `torch.autograd.Function.forward` 未转成 tuple，输出及高阶梯度图因此断开。已修复 gated loss、gated VJP、路由二阶、专家合并二阶及物理反投影二阶的对应返回值。
- 修复后 [完整测试](unittest.log) 为 102 项通过；包括真实 CUDA kernel 编译、前向、一阶及部分二阶 VJP。
- 单次物理更新：混合有效反馈与全部无效反馈均通过，同精度 eager 对照见 [mixed](update-mixed.json) 和 [none](update-none.json)。
- [两次反馈端到端检查](native-meta-hvp.json)：batch=2，expert=4，top-k=2，width=32，hidden=64，flow steps=2；FP32 状态、BF16 计算。候选与同 dtype eager 的 51 项比较通过，覆盖 13 个参数组的外层梯度及 HVP；固定路由边界余量最小 0.06667。比较阈值是 atol=0.005、rtol=0.01，梯度相对 L2 ≤0.1、余弦 ≥0.98，近零梯度使用绝对阈值，具体见 JSON。该配置的最大绝对差约 1.54e-5。
- FP64 中心差分只验证 eager 参考模型，并非直接验证 TileLang kernel；其方向导数绝对误差约 5.35e-12。二阶结果仍局限于短序列、固定路由的小尺寸测试，不代表任意阶自动微分或长轨迹均正确。

## 无 profiler 的性能测量

相同合成工作量：batch=2、experts=16、top-k=2、width=128、hidden=256、两个反馈事件、4 个 flow steps，FP32 状态、BF16 计算；分别预热 30 次、计时 100 次。下表为同步主机墙钟时间，包含 Python、kernel 启动、检查和同步，但不包括数据加载、视觉编码、分布式通信或优化器。在线指无 outer meta backward，meta 指包含外层梯度。

| 模式 | 后端 | p50 ms | p95 ms | 峰值 allocated |
|---|---|---:|---:|---:|
| online | eager | 12.574 | 15.269 | 41.88 MiB |
| online | TileLang | 13.733 | 14.881 | 41.89 MiB |
| meta | eager | 21.004 | 23.249 | 42.63 MiB |
| meta | TileLang | 34.854 | 40.942 | 43.64 MiB |

TileLang 的 p50 分别慢约 9.2% 和 65.9%；这是一次小尺寸合成测试的结果，不能外推到其他 batch、维度或生产模型。4 份原始 JSON 同目录保存，含 current-stream CUDA event 分布；CUDA event 时间包括流上排队和等待，不能等同于 GPU kernel 实际占用时间。每次 rollout 从初始状态开始，随后在两个事件间携带状态。

## 独立 Nsight 轨迹

[nsys-meta.nsys-rep](nsys-meta.nsys-rep) 为单独的一次带 NVTX 的 meta profiling，5 次额外预热、各 10 次主机与 CUDA event 测量、另含第一次执行；不是上表的无 profiler 计时。对应报告为 [CUDA API](nsys-summary_cuda_api_sum.csv)、[GPU kernel](nsys-summary_cuda_gpu_kern_sum.csv)、[NVTX](nsys-summary_nvtx_sum.csv)。

整个被追踪进程累计记录约 22,286 次 `cudaLaunchKernel`/`cuLaunchKernel`，737 次 `cudaStreamSynchronize`；包含首次执行、预热和测量，不能直接等同于单个训练 step。GPU 汇总中 10,920 次同名 `main_kernel` 聚合占 kernel 服务时间的 54.1%，还存在大量 cast/copy、逐元素及 fill kernel。该聚合名称不能区分不同 TileLang 算子，API 时间求和也不能直接等同端到端省时；这些现象支持继续调查细粒度 launch、类型转换和同步，但尚不能定量归因。

下一步应先做受控消融：细分每个 kernel 的 NVTX 范围与调用次数；分别测量状态安全检查的同步、packing/cast、路由与散射；再逐项融合或批量化，保留原始 A/B 的无 profiler 计时，并同时复测数值及长链元梯度。不要把某个 kernel 的累计时间直接当作端到端收益。

## 复现

服务器项目目录中以 `CUDA_VISIBLE_DEVICES=0`、`CUDA_HOME=/usr/local/cuda-12.9` 设置单卡，`TTT_PYTHON=$PWD/.venv/bin/python`、`TILELANG_CACHE_DIR=$PWD/cache`，运行 `bash benchmarks/run_a100_checks.sh <输出目录>`。该脚本先验证，失败即停止性能阶段；生成的 JSON 和日志保留具体参数。Nsight 使用 `nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none` 包装 `benchmarks/profile_a100.py`，工作量同上并启用 `--nvtx --warmup 5 --repeat 10`；工具输出见 [nsys-meta.log](nsys-meta.log)。追踪开销不用于无 profiler 的 A/B 计时。
