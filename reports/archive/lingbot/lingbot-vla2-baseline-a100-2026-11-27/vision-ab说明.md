# LingBot-VLA2 视觉 patch Conv3d 的隔离 A/B

同一 A100、同一已严格加载的 10,000-step checkpoint、同一随机种子、三张 224×224 全零图、同一机器人状态/动作噪声、batch=1、10 次去噪，BF16，Robby fused MoE、视觉与 joint attention 为 eager、未使用 torch.compile。同步主机墙钟时间从 GPU 输入 tensor 到模型动作 tensor 输出，不包含图像 CPU 预处理、H2D、动作反归一化或机器人通信，不是闭环时延。原始 [脚本](vision_ab_ling.py)、[日志](vision-ab.log)、[JSON](vision-ab-result.json)。

此为同进程内、视觉 patch embedding 的一次性动态替换（见脚本 `linear_patch`），未修改上游仓库或预训练权重：原 `Conv3d(3,1024,kernel=(2,16,16),stride=(2,16,16))` 对每个完整 patch 的非重叠卷积，可重新表示为将每个 patch 拉平后使用原权重的 `F.linear`。仅限该 patch 粒度和输入布局的实验，不是对任意卷积的替换。

初次完整输出前，重用真实视觉输入检查 patch 输出，原 Conv3d 和 Linear 在该全零图用例逐位相等；但单次完整动作输出比较最大绝对差 0.03125、相对 L2 差 0.00477、余弦 0.999989。未测同条件原路径 A/A 波动，不得将动作差异直接归因于替换，也不能据此宣称端到端一致或机器人任务质量不变。真实图片、动作与轨迹仍需另行验证。

| 工作负载 | 无 profiler、预热后同步墙钟 p50 |
|---|---:|
| 原 Conv3d，前组（3 次） | 5,066.48 ms |
| Linear（10 次） | 644.78 ms |
| 原 Conv3d，后组（3 次） | 5,104.59 ms |

两个用于检查输出的首次采样合计记录 720 次 Robby fused、失败/回退为 0；性能计时阶段关闭计数，不能断言逐次都记录了后端情况。结果表明该受限运行的缓慢主要来自视觉 patch Conv3d 的退化路径；Linear 版本仍未对齐官方 FlashAttention 和编译部署栈，644.78ms 不能作为官方 130ms 的直接比较，也不能推断加入 TTT 后时延。
