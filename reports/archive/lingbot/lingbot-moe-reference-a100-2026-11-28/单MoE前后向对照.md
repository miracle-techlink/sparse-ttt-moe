# A100 单 MoE fused / 可微 eager 数值对照

2026-11-28。在 A100 GPU6 上用**合成权重与输入**检查一个 LingBot 动作 MoE：E=32、token=51、hidden=768、intermediate=512、top-k=4，BF16。两种实现使用完全相同的输入、权重、选中专家、gate 和上游梯度；模型没有加载 checkpoint，没有训练。这是单 block 数值实验，不是完整 LingBot 精度或性能对照。

可微 eager 参考已对齐原 fused 的门控顺序（激活先乘 routing weight，再做 down projection），并将选中专家结果以 FP32 累加后转回 BF16。以下对比两个固定随机种子：

| 指标 | seed 971 | seed 1729 |
|---|---:|---:|
| 前向最大绝对差 | 6.10e-5 | 3.05e-5 |
| 前向相对 L2 差 | 3.33e-5 | 1.91e-5 |
| hidden 一阶梯度最大绝对差 | 1.83e-4 | 1.22e-4 |
| hidden 一阶梯度相对 L2 差 | 4.89e-3 | 4.93e-3 |
| gate 一阶梯度最大绝对差 | 1.22e-4 | 0 |
| gate 一阶梯度相对 L2 差 | 9.17e-5 | 0 |

在这两个输入上，以 `create_graph=True` 求导后，原 fused 的 hidden 与 gate 一阶梯度都**不保留可导图**，不能对它们再次求导。eager 路径的同方向二阶向量积可计算，两个输入梯度分量的范数分别为 4.66 / 3.94 和 4.51 / 4.26。此结果说明该实际 fused backward 在本例不支持所需的 double backward，不是对其他 kernel / 其他配置的一般性证明。

参考在更早实现中用 BF16 累加 expert 输出时，两个种子的 forward 相对 L2 差约 0.00301 / 0.00303；改为 FP32 累加后下降到上表数值。hidden 梯度仍有约 0.49% 相对 L2 差，具体原因未隔离；BF16 cast / 累加顺序只是可能原因，不能宣称已精确定位。该实验未设置可推断全模型质量的误差阈值，不应以“逐位一致”描述。

GPU 进程监控为约一秒轮询；此次 GPU6 仅在部分采样点看到测试 PID，短时并发仍有盲区。见 [最终数值 JSON](compare-final.json)、[最终日志](compare-final.log)、[GPU 监控](gpu-monitor-final.log)、[对照脚本](../../../../benchmarks/verify_eager_vs_lingbot_fused_moe.py)；早期 BF16 累加结果见 [历史 JSON](compare.json)。
