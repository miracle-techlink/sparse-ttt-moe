# A100 两层 LingBot + TTT 推理配对初测

**实验原型，不代表训练后性能或机器人质量。** batch=1，三张224²合成图片，50个动作+1 state token，10次去噪；BF16，Qwen视觉 FlashAttention，joint attention eager、部署三处 compile 包装，fused MoE fallback 禁止。视觉 patch 为避免本机 Conv3d 退化使用 linear 实验替换。模型和权重在同一进程，hook 前后显式清 Dynamo 缓存再重建编译包装，分别预热至 graph 数稳定；固定噪声在计时外克隆。TTT 接入 action MoE 两层 `[0,4]`，复用选择语义但当前重新计算 top-k，d=128、h=256、32 fast experts、k=4、scale=.1，随机快权重和投影；当前含 PyTorch 状态 materialization、路由和 TileLang BMM，并非优化后的融合算子。

| 阶段 | p50 ms | p95 ms | 样本 |
|---|---:|---:|---:|
| 无 hook 前 | 242.35 | 245.99 | 10 |
| hook 安装、scale=0 | 251.93 | 269.20 | 10 |
| 非零 TTT | 639.13 | 644.83 | 10 |
| 移除 hook 后 | 261.93 | 270.03 | 10 |

10 次不适合得出稳健尾分位结论；阶段各次 unique_graphs 增量为0，但仍有 graph break。非零阶段相对前后无hook p50 差约377–397ms；不能按此线性外推9层。2秒 NVML 轮询按采样窗口及前后各2秒核对，每阶段只观察到一个 GPU0 的 NVML 宿主 PID，其出现时段和显存与本模型进程相符；未直接映射 shell PID，无法排除采样间隔内短时干扰。

独立、带 Python track_reads 诊断（不计入性能）两层均读10次。由于该诊断与计时的 track_reads 状态不同，当前还没有独立证明**计时路径**确实读取了改变后的状态；非零latency不单独构成该证明。当前9层后续实验追加同一计时路径的状态重绑定可见性诊断。

另测一次显式合成 latent feedback：同步写入35.62ms，写入加完整采样679.29ms；只有一次样本且写入使用 PyTorch+安全检查，不等于真实物理反馈性能，也不证明 compiled 采样已读取该次更新。固定输入 A/A 相对 L2 .00399；零scale与基线 .00374；随机非零 TTT 与基线 .00539，但数值波动/随机模型均使其不能说明任务效果。

本次 [原始JSON](paired-2-v4.json)、[日志](paired-2-v4.log)、[2秒GPU进程监控](gpu-monitor-paired2-v4.log)、[paired脚本快照](paired_lingbot_sampling-v4.py)。较早两次分别因 compiled velocity None 和 hook 被缓存图跳过失败，以及一次缺 CUDA_HOME；已保留失败日志，不能把失败样本算作有效配对。
