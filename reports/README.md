# 实验报告与原始数据

主要结论及实验限制见[实验记录](../docs/实验记录.md)，算子实现和性能口径见 [profiling 文档](../docs/A100全路径验证.md)。本目录保留实验报告、原始测量、日志和复现脚本；不同实验轮次不能直接相减归因。

## 报告入口

- [LingBot 整模型与反馈实验](lingbot-e2e-fullmodel-a100-2026-11-28/)：整模型的合成与真实记录诊断、GDN 对照；该目录仍有新增实验文件。
- [真实反馈数据核验](real-feedback-audit-2026-11-28/真实反馈数据核验.md)：数据字段、时间对齐及 checkpoint 映射限制。
- [端到端读取候选](ttt-e2e-read-candidates-a100-2026-11-28/说明.md)、[CPU 元梯度数学验证](physical-e2e-meta-reference-2026-11-28/数学验证说明.md)和 [LingBot 侧路数值验证](lingbot-e2e-reference-numeric-2026-11-28/验证说明.md)。
- [九层反馈 profiling](lingbot-e2e-nsys-2026-11-28/九层反馈Profiling与MoE候选.md)和 [MoE 稳定分组候选](lingbot-moe-grouped-a100-2026-11-28/稳定分组候选.md)。

## 归档

- [A100 独立层验证与优化](archive/a100/)：原始验证、优化报告和采集数据。
- [LingBot 历史实验](archive/lingbot/)：模型采样、路由复用、读取和反馈候选。
- [CPU 与前端检查](archive/cpu/)：CPU 数值对照和 macOS 前端预检。
- [其他参考和诊断](archive/other/)：GDN 参考与分组 MoE 诊断。

仍在增加结果的目录及其直接引用保留在原位置，避免影响进行中的实验。实验脚本默认产生的新结果可能继续出现在 `reports/` 根目录，归档不会自动移动新结果。
