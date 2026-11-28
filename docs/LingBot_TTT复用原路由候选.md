# LingBot TTT：使用 MoE 实际路由的实验候选

代码 `sparse_ttt/integrations/lingbot_reuse_route.py` 和 `patches/lingbot_vla2_export_route.patch` 是**独立的推理实验**。补丁仅可应用到独立 LingBot checkout；不会修改上游仓库。没有联合预训练或机器人质量验证。

原先 sidecar 从 MoE 的 router logits 重新计算 sigmoid／softmax、修正偏置、top-k 和选中权重；本方案令上游 MoE 只在 `_ttt_export_route=True` 时额外输出它在本次 forward 已实际使用的 `selected_experts` 和 `routing_weights`，接入 hook 后立即把输出还原为原有 `(hidden_states, router_logits)`，其余网络接口保持不变。不额外做第二次 top-k，但 TTT 仍有自身状态索引、计算和输出融合，不宣称复用 dispatch 或通信。用真实结果而非重算可保留平票时上游实际选择和修正权重的语义。

原层 flag 默认为 False，关闭时原 return 与行为不变。hook 注册和删除不得与并行执行交叠；上游其他 hook 若依赖原 MoE 内部原始返回 tuple，需要额外兼容验证。每个 session 的状态不按 token 复制，采样期间冻结；物理反馈按继承实现的同步合成更新，不代表真实传感反馈。

目前采样、反馈和 reset 必须由调用者串行执行，并确保跨 CUDA stream 的写入完成后才启动读取。实现没有为完整去噪过程提供统一状态快照，也没有跨线程互斥或 CUDA event/wait；并发更新可能使不同层读到不同版本，或在写入完成前读取。reset 会清除缓存的实际观测及合成观测，新的 session 必须重新准备反馈。

反馈参考实现对 FP32 状态使用 FP32 前向和解析梯度；实际推理读取对输入、权重及部分中间值执行 BF16 取整。因此反馈是 FP32 代理目标的更新，不是 BF16 读取实际算子的精确梯度。要研究混合精度反馈，需要明确代理梯度定义并额外验证误差。当前状态可见性检查将所有 bank 同时放大，能验证整体路径对状态变化有反应，不能证明各层或真实小幅更新均产生可辨别的输出变化。

CPU 测试覆盖 sigmoid/softmax、bias、top-k 平票、原始与重建路由、重复启用拒绝、退出移除 flag 及 unpatched fail-closed。A100 上完成 B=2、T=51 的真实上游 MoE 路由检查，以及复用路由时 direct 和 opaque 两个后端的数值 smoke test；这不是机器人任务质量验证。

## A100 采样对照

采用 LingBot-VLA 2.0 checkpoint、batch 1、9 个 TTT 层、10 步去噪，输入为合成图像和文本。使用 FlashAttention、官方 compile 包装及相同模型进程中的前后无 hook 基线；TTT 状态为随机初始化，读取比例 0.1。以下是无 profiler 的单次实验中位数，GPU-ready 为 10 次，CPU 预处理到动作回传为 5 次，不能视为真实机器人的传感到执行延迟。

| 后端 | 无 TTT 前 / TTT / 无 TTT 后：GPU-ready | 无 TTT 前 / TTT / 无 TTT 后：CPU pipeline |
|---|---|---|
| 复用路由 + TileLang direct | 261.45 / 631.66 / 246.47 ms | 258.09 / 659.09 / 261.67 ms |
| 复用路由 + TileLang opaque | 267.76 / 284.80 / 258.41 ms | 268.48 / 275.87 / 261.25 ms |

两个后端在不同进程分别测量，不能把它们的差额直接归因于某一项改动。opaque 是可选实验后端，不默认启用。模型仍有 Dynamo graph break 和编译异常回退；稳态无新编译不代表全图已编译。实验采样期间不更新状态，单次合成反馈写入另行计时，不能当作真实反馈更新的稳定延迟。

针对 opaque 的额外 profiler rollout 在 warmup 后执行，关闭读取计数并使用非零状态：90 个唯一自定义算子事件分别通过 trace External id 关联到 3 个 CUDA kernel，共 270 个，三个 grid 形状各 90 次；CUDA correlation ID 均唯一。该 trace 是对实际执行次数的检查，不用于无 profiler 的延迟统计。原始轨迹位于 A100 机器 `route-reuse-study/results/opaque-kernel-trace.json`，统计及脚本位于本项目 `reports/lingbot-vla2-route-reuse/`。NVML 每约 2 秒轮询没有观察到其他 GPU 0 进程，但不能排除轮询间的短暂干扰。
