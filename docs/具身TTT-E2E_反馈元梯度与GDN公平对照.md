# 具身 TTT-E2E：反馈、元梯度与 GDN 公平对照

更新：2026-11-28。本文是基于现有代码的**数学与实验设计**；没有启动联合预训练，也没有声称完成 GDN 对照实验。当前九层 LingBot 原型的局部 latent MSE 及其解析更新，不等价于本文提出的端到端动作损失更新。

## 结论先行

要实现与 [TTT-E2E](https://arxiv.org/html/2512.23675) 同精神的动作模型，反馈到来之后必须重跑完整动作网络，让**网络末端的动作 flow matching 损失**对 session 私有快权重求梯度；外层训练再穿过这次更新优化未来动作损失。执行过的动作属于行为数据，不自动等于正确动作。若只有物理后果、没有可信动作标签，也不能凭空得到理想动作：可用真实传感做网络末端物理预测，再用未来动作损失做元优化，但内外任务不同，须明确标成这一变体。

## 1. LingBot 的动作流和时间顺序

令机器人交互时间为 $t$，flow 时间为 $\tau$；两者不同。$c_t$ 只含执行动作前可见的图像、语言、机器人状态和合法历史。一次动作采样在固定快状态 $W_t$ 下，从噪声迭代得到动作 chunk；采样的去噪步骤不自动产生真实物理反馈，也不应自动把它们当成写入事件。

服务器本次测量使用的 `modeling_lingbot_vla_v2.py:788–794,908–911` 使用如下约定。给定动作标签 $a$ 和独立噪声 $\epsilon\sim\mathcal N(0,I)$，有

\[
x_\tau=(1-\tau)a+\tau\epsilon,\qquad u_\tau=\epsilon-a,
\qquad \widehat u_\tau=v_{\theta,W}(c_t,x_\tau,\tau).
\]

LingBot 从 $\tau=1$ 的噪声向 $\tau=0$ 积分。代码中的 `loss_type="fm"` 为逐元素 MSE，`"L1_fm"` 为逐元素 L1；实验应使用所测 checkpoint / 配置的实际选项，不能一概写成 MSE。[LingBot-VLA 2.0 论文](https://arxiv.org/abs/2607.06403)、[LeRobot 的 LingBot 配置说明](https://huggingface.co/docs/lerobot/main/en/lingbot_vla_v2)。

执行命令后，才获得物理反馈 $y_{t+1}$；$a_t^{\rm exec}$ 表示实际执行并对齐到模型动作表示的**命令**，不等同于测量到的关节位置 $s_{t+1}$。动作维、归一化、时间戳、控制周期和实际执行的 chunk 部分都需要对齐。

## 2. 方案 A：有可信动作标签时，动作损失端到端更新

假设反馈后获得与执行前上下文对应的可靠动作标签 $a_t^{\rm sup}$：例如同一状态下的专家 / 人工介入动作，或经真实后果验证且明确视为行为克隆目标的执行动作。$M$ 标记有效机器人维度和已知动作时间片，$\omega_t\ge0$ 是由真实反馈得到且停止梯度的可靠性或成功权重，可取 1。则一次内层损失为

\[
\boxed{\displaystyle
\mathcal L_{\rm in}^{\rm act}(W;\theta)
=\omega_t\,\frac{\sum_j M_j\,\rho\!\left(v_{\theta,W}(c_t,x_\tau,\tau)_j-(\epsilon-a_t^{\rm sup})_j\right)}{\max(1,\sum_jM_j)},
\qquad W^+=W-\eta\nabla_W\mathcal L_{\rm in}^{\rm act}.}
\]

$\rho$ 按配置选平方误差或绝对误差。梯度必须从**最终 action velocity 输出**经过所有相关动作层、输出投影和快专家回传，而非只对局部专家输出求 MSE。$\theta$ 在单次线上更新时冻结；$W$ 是选定层、选中 session 的快状态。

重要的因果和监督条件：

1. $c_t$ 不得包含 $y_{t+1}$；反馈只能在动作执行后用于构造权重 / 标签和下一次更新，不能进入过去那次预测的输入。
2. 只执行部分 chunk 时，不能把未来未执行命令当作真实标签。仅对输出设置 mask 未必足够：还要保证 action 模型的输入和 attention 不从未知 chunk 坐标泄漏未来信息，并使训练和在线遮蔽语义一致。
3. 无论权重是多少，真实执行命令只是行为动作。$\omega=1$ 是自模仿，可能巩固失败；用成功 / 置信度做非负加权可得到重加权行为克隆，不等于对真实机器人回报的无偏策略梯度，也不能保证改进。专家标签、反馈权重及行为分布覆盖必须分别报告。

这种内层损失与外层动作 flow 属于相同任务族，最接近 TTT-E2E 的端到端任务目标；不同数据来源和权重仍可能造成分布差异。

## 3. 方案 B：只有真实物理后果，没有理想动作标签

真实力、触觉、视觉或状态后果不会自动告诉模型“原来应该输出哪个动作”。一种可实现变体是在动作侧增加**末端物理预测头**，显式让它依赖经过快专家的动作隐藏表示：

\[
\begin{aligned}
h_t&=h^{\rm action}_{\theta,W}(c_t,a_t^{\rm exec}),\\
\widehat y_{t+1}&=H_\psi(c_t,a_t^{\rm exec},h_t),\\
\mathcal L_{\rm in}^{\rm phys}
&=\tfrac12\big\|M_y\Sigma_y^{-1/2}\big(\widehat y_{t+1}-\operatorname{sg}(y_{t+1})\big)\big\|^2,\\
W^+&=W-\eta\nabla_W\mathcal L_{\rm in}^{\rm phys}.
\end{aligned}
\]

$M_y$ 为有效通道及时间 mask，$\Sigma_y$ 表示预先规定的尺度 / 噪声归一化；真实反馈是常量标签，不把梯度穿过历史真实机器人执行过程。该设计的内层损失是**网络末端物理预测损失**，外层可优化未来动作 flow loss；两者不同，不能将它表述为与动作任务同损失的严格 TTT-E2E。

已检查的 LingBot 代码将现有未来 depth/video 头接在 `outputs_embeds`（prefix）上；当前九层快专家接在 action MoE suffix 上。不能默认现有头对这些快权重有有效梯度。新头 / 改接路径必须用固定输入逐层测 $\|\partial\mathcal L_{\rm in}/\partial W_e\|$，并做断开侧路的负对照；还要确认目标反馈在事件到来时确实可得。若对实际后果成本直接求动作梯度，真实机器人环境一般没有可直接反向的计算图；必须另有经验证的可微动力学近似或明确的策略梯度估计，不能直接把传感值当作可微环境。

## 4. 多次更新的精确元梯度

设一个轨迹内有 $J$ 个按因果顺序可用的反馈事件。$\theta$ 是慢参数，包含网络参数、可学习初始化等；$W_0=I_\theta$。定义

\[
W_{j+1}=U_j(W_j,\theta)
=W_j-\eta_j\,G_j(W_j,\theta),\quad
G_j=\nabla_{W_j}\mathcal L_{{\rm in},j},\quad
\mathcal J=\mathcal L_{\rm out}(W_J,\theta).
\]

使用未来、与内层事件严格分开的动作 flow 样本作为外层目标；如训练物理预测头，其参数 $\psi$ 包含在此处的 $\theta$ 中。下面的梯度条件于给定的离线轨迹或固定事件，不包含在线策略改变造成的轨迹分布变化。若优化真实在线期望回报，还需另行考虑策略 / 环境分布项，不能把离线元梯度当成完整的 on-policy 梯度。令 $\lambda_J=\nabla_{W_J}\mathcal J$，逐事件反传：

\[
\boxed{\displaystyle
\lambda_j=\left(\frac{\partial U_j}{\partial W_j}\right)^\top\lambda_{j+1},\qquad
\nabla_\theta\mathcal J
=\partial_\theta\mathcal J
+\left(\frac{\partial I_\theta}{\partial\theta}\right)^\top\lambda_0
+\sum_{j=0}^{J-1}\left(\frac{\partial U_j}{\partial\theta}\right)^\top\lambda_{j+1}.}
\]

若 $\eta_j$ 是常数，则 $\partial_WU_j=I-\eta_j\nabla_W^2\mathcal L_{{\rm in},j}$，$\partial_\theta U_j=-\eta_j\partial_\theta\nabla_W\mathcal L_{{\rm in},j}$；如果学习率依赖 $W$ 或 $\theta$，还必须对学习率求导。实际使用 Hessian-vector product，无需显式构造 Hessian。采样噪声可重参数化；真实反馈、标签、mask 和外部权重按设计停止梯度，不能顺带截断参数化 gate、投影或初始化路径。

top-k 的**索引**在不发生切换的区域按固定离散选择求导，选中 gate 和快网络连续路径仍应求导；平票和路由变化点不可当成普通光滑函数。L1 在零点不可微，其高阶导数约定需要单独测试；若改为平滑损失，必须标明已改变训练目标。多事件、跨专家共享误差、mask、初始化、gate 和全部慢参数的元梯度应使用小规模 FP64 参考、方向有限差分与 GPU 数值对照验证。不能把 `first-order` 截断或冻结路由近似误称为完整元梯度。

## 5. 同信息、同状态与计算预算：三组对照

同一 LingBot checkpoint / 主干、同一在线可用信息 $(c_t,a_t^{\rm exec},y_{t+1})$、动作表示、交互事件、上下文和目标标签；动作侧 36 层中选相同九层，统一 session reset、feedback 时间和评测轨迹。

| 组别 | 状态及写入 | 用途 |
|---|---|---|
| 标准 GDN | 使用原生 gated delta rule；其 $k,v,\alpha,\beta$ 可以使用同样的真实可用反馈编码 | 原始结构的参考基线，按预算调整维度 / 头数 |
| 稀疏 GDN | 复用原 MoE 路由，对选中线性矩阵做 gated delta rule，接收相同反馈 | 控制路由结构，辅助区分路由与线性状态的影响 |
| 线性 E2E-TTT | 线性矩阵作为快模型，用与非线性方案相同的端到端动作或物理损失及元训练更新 | 分离“换任务损失 / 外层优化”带来的影响 |
| 非线性 Sparse TTT-MoE | 双层快专家，用同一个端到端内层损失、外层损失和更新时间 | 测量非线性快状态与稀疏路由的增量 |

GDN 的每次事件可写作 $\bar S_e=\alpha_e S_e$、$S_e^+=\bar S_e+\beta_e(v_e-\bar S_ek_e)k_e^\top$，未选专家保持原样；此处是一种稀疏专家化的对照设计，并非声称原始 GDN 自带该 MoE 路由。GDN 更新用同一事件的信息，不能把真实反馈只给 TTT。

一个可计数的起点：

- 当前 TTT 每层每 session 为 $E=32$、top-4，$A_e\in\mathbb R^{128\times256}$、$B_e\in\mathbb R^{256\times128}$。每专家 65,536 个 FP32 数，整层 2,097,152 个，即 **8 MiB**；九层 **72 MiB**。
- GDN 令 $E=32$、top-4、$S_e\in\mathbb R^{256\times256}$，则其裸 FP32 状态也为每层 8 MiB、九层 72 MiB。按乘加次数，每个选中专家 TTT 的两次线性读取与 GDN 的一次 256 维矩阵读取均使用 65,536 个权重乘加。
- 这**不代表端到端计算相等**：GDN 的输入 / 输出投影、门控与状态更新，TTT 的非线性、投影、路由、整网反向、workspace 与同步都要计入。还要纳入状态初始化、快照、双缓冲、优化器动量、临时缓存、训练激活和通信，不能只报裸矩阵大小。更大 GDN 隐藏维也会改变慢参数预算，须一并报告。

应分别报告固定状态预算下的延迟 / 质量曲线、固定设备时间或 FLOPs 下的状态 / 质量曲线，以及等数据、等训练计算下的性能。先实测再调整层数、维数、专家数、更新频率或并发数，使预算落在预设容差范围；不要通过理论乘加假装达成墙钟等算力。统计 read、反馈 write、完整 action sampling、吞吐和显存峰值，给无 TTT 基线、预热、p50 / p95、同步与输入预处理口径。对多物体 / 接触、不同物理参数、长时干扰、反馈延迟及噪声的相同轨迹，测未来动作 flow loss、任务成功率、恢复率、反馈梯度与未来动作梯度的对齐、状态干扰，以及独立重复种子置信区间。无法同时精确匹配的预算用多组 Pareto 曲线呈现。

**什么条件下能说一次 TTT 更新优于一次 GDN 更新？** 对固定未来样本，分别把两个方案的更新写成 $z_m^+=z_m-\eta_m d_m$，其中 $m\in\{T,G\}$、$z_T=W$、$z_G=S$；GDN 的 $d_G$ 包含其实际衰减和 delta 更新，不假装它一定是任务梯度。设未来动作损失 $J_m(z_m)$ 在两次更新邻域分别为 $L_m$-smooth，$g_m=\nabla J_m(z_m)$。下降引理的上下界给出：若

\[
\eta_T\langle g_T,d_T\rangle-\eta_G\langle g_G,d_G\rangle
>J_T(z_T)-J_G(z_G)+\tfrac12\sum_{m\in\{T,G\}}L_m\eta_m^2\|d_m\|^2,
\]

则该固定未来样本上 $J_T(z_T^+)<J_G(z_G^+)$。它明确包含未更新前的模型差异；若两者初始损失恰好相同，只需 TTT 的一阶对齐优势超过二阶项。该条件既不是架构自动满足的结论，也不是闭环成功率保证；需在不跨越 hard top-k 非光滑边界等局部假设下独立测量，并匹配各方案预算。

## 6. 当前进度与实现缺口

1. 已有：九层 LingBot 推理侧路、原 MoE 路由复用、只读 TileLang custom op、局部 FP32 latent 反馈解析更新与 A100 合成性能测试。详见 [A100 总报告](../reports/lingbot-vla2-ttt-optimization-2026-11-27/总报告.md)。
2. 尚无：本文端到端动作损失的 LingBot 内层完整反向、真实传感与动作标签对齐、接入动作侧的物理预测头、完整多事件模型级元梯度、同预算 GDN 实验和机器人任务效果。
3. 现有 `tilelang_opaque` 读取后端明确是推理专用、没有训练反向。已有其他独立元梯度候选不能自动证明它支持本文整网 E2E 路径。必须先用可微 reference 跑通并做数值验证，再实现相应训练 kernel。
4. 状态更新与采样需明确快照、session 与 stream 同步；现有反馈原型的更新后有限值检查及真实反馈映射仍待完成。本文只提出下一阶段工程和实验，不启动联合预训练。

## 7. 最小数学验证

独立 CPU FP64 合成小模型使用两层稀疏快专家、两个已完成物理反馈事件和一个未来动作 flow 外层损失，采用与所检查 LingBot 代码相同的 flow 时间方向。固定离散路由、选中 gate 保留梯度，在一个样例中：单事件 HVP / 混合导数组装与自动微分最大绝对差为 $2.71\times10^{-20}$；两事件中对初始状态、慢参数和学习率的四个方向做中心差分，最大绝对差为 $3.21\times10^{-11}$。同时验证跨专家 Hessian 项非零，一阶近似与完整元梯度不同。

这是数学路径验证，不是 LingBot 整模反向、真实机器人、TileLang 或 GDN 的数值 / 性能对照。复现脚本、限制与完整结果见[数学验证说明](../reports/physical-e2e-meta-reference-2026-11-28/数学验证说明.md)。
