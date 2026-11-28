# 数学证明与 GDN 对照

本文件先确定 V1 的语义，再比较可选更新形式。这里的非线性 TTT-MoE 是研究原型：尚无证据表明它在机器人任务上必然优于 GDN，也不等同于 TTT-E2E、LaCT 或 uTTT 的原始实现。

## 1. 先说结论

V1 选用**每条轨迹独立的 top-k 非线性快权重专家 + 真实物理反馈预测误差 + 对内层更新求元梯度**。它与现有因果参考代码的数学定义一致，适合先验证因果、梯度和 kernel；物理任务收益仍需实验。

| 形式 | 状态 / 内层目标 | 优点 | 对机器人 TTT 的问题 |
|---|---|---|---|
| GDN | 线性矩阵状态；带门控的 delta 递推 | 递推结构允许高效 chunk 算法，是强基线 | 标准状态读出为线性映射；真实反馈如何编码需公平设计 |
| TTT-E2E | 对所选 Transformer MLP，以语言模型 next-token 损失做内层更新 | 训练和推理都定义为明确任务目标，外层可穿过更新 | 原工作目标是语言预测，直接用整模型反传到机器人会有延迟和内存代价 |
| LaCT | 层内非线性快权重；一个块上计算内层更新 | 大块可用 GEMM；有针对内梯度和外层梯度的专用算子 | 块边界才更新；大块的反馈延迟不一定适合控制 |
| TTT-MoE | 稀疏路由到逐层私有快权重专家 | 可以按专家分组计算，激活计算稀疏 | 存储全部专家状态仍随专家数增长；小组太碎会降低硬件效率 |
| uTTT-MoE | 不同层共享快权重专家池 | 跨层复用状态，内存组织有新选择 | 层间读写冲突、同步和计算图更复杂，暂不作为 V1 |
| **物理反馈 MSE（V1）** | 已执行动作与历史状态预测真实后续观测；对选择的非线性快权重求梯度 | 内层更新与物理交互直接对应，能做严格数值检查 | 传感量噪声、量纲、预测目标与路由选择会影响实际效果 |

以上概括分别参考 [FLA 的 GDN 递推](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/naive.py)、[TTT-E2E](https://github.com/test-time-training/e2e)、[LaCT](https://github.com/a1600012888/LaCT) 和 [uTTT](https://github.com/Zefan-Cai/uTTT)。上游 LaCT/uTTT 使用的内层更新与下文物理反馈 MSE 不同；不能把它们视为同一个目标函数。

## 2. V1 因果顺序与状态

对一个 session，在真实时间 `t`：

1. 用已有历史和观测得到上下文 `c_t`，由快状态 `W_t` 产生动作。动作生成时的 flow matching 去噪步共享这一快状态，**不更新状态**。
2. 执行动作 `a_t`，保存动作实际执行值、上下文、路由结果、状态版本。
3. 等反馈 `v_t` 真实到达后，计算物理预测误差并更新选中的专家，得到 `W_(t+1)`。
4. 下次动作才能读取 `W_(t+1)`。无反馈或无效反馈不写入；reset 后旧反馈不得写入新轨迹。

状态属于 `(session, expert)`；相同 expert 编号并不允许不同机器人共享其快权重。只用真实已执行动作和已到达反馈，避免把未来观测或计划动作当作已发生结果。单次提交必须消费对应版本；迟到、重复或过期反馈的处理必须显式定义。

实现边界：V1 依赖调用方维护固定 batch lane 和单一 state lineage，不支持把 pending 混用到另一个独立初始化的 state；数字 version 只检查同一 lineage 内的过期情况，不是全局 session 身份。采样 pending 与提交反馈之间必须保持慢参数不变，当前没有参数版本守卫。部署并发或跨批调度前需实现并测试这些守卫。

## 3. 选定的单事件数学形式

对一个有效 session，设物理 query `q = tanh(Q[c_t; a_t] + b_Q) ∈ R^d`，路由从 `c_t` 选出专家集合 `S`，每个选中门值 `g_e` 为连续可微标量；集合 `S` 在当前分段导数内固定。快权重 `A_e ∈ R^(d×h)`、`B_e ∈ R^(h×d)`，共享物理输出头 `P ∈ R^(p×d)`、`b ∈ R^p`。所有向量为列向量。

\[
\begin{aligned}
z_e &= A_e^\top q, & h_e &= \tanh(z_e), & o_e &= B_e^\top h_e,\\
\hat v &= P\sum_{e\in S}g_e o_e+b, & r&=\hat v-\operatorname{stopgrad}(v_t),\\
\ell_t &= \frac{1}{2p}\|r\|_2^2, & u&=P^\top r/p,\\
G_{B_e}&=g_e h_e u^\top, &
G_{A_e}&=g_e q\left[(B_eu)\odot(1-h_e^2)\right]^\top,\\
A_e^+&=A_e-\eta G_{A_e}, & B_e^+&=B_e-\eta G_{B_e}.
\end{aligned}
\]

未选中专家原样保留；`η` 为 V1 的正学习率。这里先将专家输出加权求和，再经**共享物理头计算一个损失**；各专家通过共享残差 `r` 耦合。不能对每个专家分别算 MSE 再相加，那是另一种算法。

### Batch、mask 与数值约定

- 每个有效 session 先计算 `0.5 * square(error).mean(sensor_dim)`，然后 session 间**求和**，不再除以 batch。各 session 的快状态与更新相互独立；这与原有 PyTorch 参考一致。
- 有效条件为预动作有效且 `feedback_valid`。无效样本输出不引入损失，权重、版本不变；要在矩阵乘法之前屏蔽无效 NaN，不能依靠 `0 * NaN`。
- 真实反馈作为监督目标被 detach；`q`、`g_e`、`P`、初始快权重等上游可训练参数在精确元梯度模式下不能被错误 detach。
- 理论式是实数运算。工程上可测试 FP32 状态及累加、BF16 专家计算，但这是数值近似，必须与 FP64/FP32 参考分别对比。

## 4. 元梯度：更新算子要支持什么

记所有选中专家快权重为 `W`，慢参数为 `θ`，`G(W, θ) = ∇_W ℓ`：

\[
W^+=W-\eta G(W,\theta),\qquad
\bar W=\bar W^+-\eta\left(\frac{\partial G}{\partial W}\right)^\top\bar W^+.
\]

对跨更新训练还需要慢参数的混合项 `-η (∂G/∂θ)^T W 的外层上游梯度`，以及外层损失对慢参数的直接梯度；如果学习率可训练，还需 `∂L/∂η = -⟨W 的外层上游梯度, G⟩`，并累积各次更新。多事件时沿时间反向传播；截断反向是另一个明确的近似，不能称为精确元梯度。

`top-k` 在边界不光滑：固定选中索引时可对选中 gate 求分段梯度，但不应声称对离散索引有普通梯度。数值测试应避开并另行报告接近切换边界的输入。

### 为 kernel 推导的精确 HVP

下面令 `U_Ae, U_Be` 是快权重方向，其他输入在此 HVP 中固定；记 `s_e = 1 - h_e²`。首先前向传播方向：

\[
\begin{aligned}
\dot z_e &= U_{A_e}^\top q, & \dot h_e &= s_e\odot\dot z_e,\\
\dot o_e &= U_{B_e}^\top h_e+B_e^\top\dot h_e, &
\dot u &= P^\top P\sum_e g_e\dot o_e/p.
\end{aligned}
\]

然后得到 `H U = D G(W)[U]`：

\[
\begin{aligned}
\dot G_{B_e}&=g_e(\dot h_eu^\top+h_e\dot u^\top),\\
\dot G_{A_e}&=g_eq\left[ (U_{B_e}u+B_e\dot u)\odot s_e
-2(B_eu)\odot h_e\odot\dot h_e\right]^\top.
\end{aligned}
\]

由于固定路由后损失光滑，实数精确数学下 Hessian 对称，因此权重方向 VJP 可由上述 HVP 计算。**`dot u` 汇总了所有选中专家，体现跨专家 Hessian 耦合；不允许每个专家独立计算各自残差。** 慢参数、输入 query、gate、物理头等混合 VJP 另需实现和验证，不能仅靠上述权重 HVP 宣称元梯度完整。

以上解析式已在一个 CPU FP64 随机样例中与 PyTorch autograd 对比：梯度最大绝对误差 `4.5e-16` 以下，HVP 最大绝对误差 `3.6e-15` 以下。此检查不等于 TileLang 或 A100 验证。

### 慢参数混合 VJP 的一种实现方式

对从快权重梯度流入的上游向量 `U=(U_A,U_B)`，定义 `j_e=U_Ae^T q`、`f=Σ_e g_e o_e`、`dot f=Σ_e g_e dot o_e`、`dot y=P dot f`。因为 `⟨G,U⟩ = r^T dot y / p`，可直接对这个标量求以下 VJP：

\[
\begin{aligned}
\bar q &= \sum_e g_e\{A_e[s_e\odot(U_{B_e}u+B_e\dot u)-2h_e\odot s_e\odot j_e\odot(B_eu)]
+ U_{A_e}[s_e\odot(B_eu)]\},\\
\bar P &= (\dot y f^\top+r\dot f^\top)/p,\qquad \bar b=\dot y/p,\\
\bar g_e &= [\dot y^\top P o_e+r^\top P\dot o_e]/p.
\end{aligned}
\]

这里的 `dot u=P^T dot y/p`。`q` 和 `g_e` 的 VJP 随后继续传给上下文编码器、物理 query 和 router；反馈标签固定不求梯度。这些是 **`G` 算子的 VJP**，写入 `W⁺=W−ηG` 的外层反向时还需要乘以 `−η` 并加上其余直接路径。上述公式在另一个 CPU FP64 随机样例中对 `q/P/b/g` 与 autograd 的最大绝对误差均低于 `1.5e-14`；仍不构成 GPU 验证。

## 5. 逐事件与 chunk 是两种更新语义

逐事件在线形式：`W_(t+1) = W_t − η∇ℓ_t(W_t)`；每收到一次有效反馈就更新。下一事件的损失在更新后的状态计算。

冻结状态的 chunk 形式：块内所有事件以同一 `W_c` 读取，块末再执行 `W_(c+1) = W_c − η Σ_i ∇ℓ_i(W_c)`。若选择平均梯度，需明确除以有效事件数并相应调整学习率；与求和不是同一配置。

**一般情况下两者不相等**：逐事件的后续梯度在已更新的权重上求值；chunk 形式是块开始权重上的梯度之和。chunk=1 可以作为一致性测试。换取 chunk GEMM 吞吐时，还必须报告从物理反馈到可被动作读取的额外延迟；不能只报告 token 吞吐。

## 6. 与外层动作模型如何连接

内层 `ℓ_t` 教快状态利用真实反馈；外层可以使用 π0 / GR00T 类动作模型的 flow matching 目标。对 `a_τ=(1−τ)ε+τa*`，一种符号约定下的条件目标为：

\[
\mathcal L_{outer}=\mathbb E\|f_\theta(a_\tau,\tau,c_t,W_t)-(a^*-\epsilon)\|^2.
\]

此处 `τ` 是模型内部去噪时间，`t` 是实际机器人交互时间。训练时仅允许 `W_t` 包含 `t` 之前已到达的反馈。该式给出可研究的任务接口，不声称本项目已经实现 π0 / GR00T 或完成联合预训练。

## 7. 验证优先级

1. FP64 参考：解析梯度、权重 HVP、对 `q/g/P/η/W0` 的混合 VJP 分别与 autograd / 有限差分比对；至少两次连续事件、top-1 与 top-k。
2. 因果与状态：反馈延迟、重复/过期反馈、reset、无效 NaN、不同 session 隔离；动作去噪不写状态；chunk=1 对齐逐事件。
3. A100：先校验 TileLang 前向、更新与外层元梯度，再测 kernel 和无 profiler 的端到端；报告路由分布、padding、state bytes、P50/P95 和反馈写入延迟。
4. 公平比较 GDN：保持同一 backbone、物理输入、训练目标及数据，分别给出相同状态字节、计算预算和反馈延迟下的质量/成本曲线；没有实测前不预设胜负。

## GDN 对照、受限表达能力证明与可证伪假设

更新：2026-11-28。本文件是数学动机和可证伪的实验假设。**当前没有证据证明 TTT 在相同端到端计算预算下优于 GDN。**

### 为什么需要上下文更新？

相同视觉外观可能对应不同的摩擦、柔顺性和接触状态。机器人执行动作前只能依据历史形成信念；执行后，位移、力、触觉等反馈才可能区分这些隐藏属性。因此需要在一条交互轨迹中，把新反馈转成对未来动作有用的状态。预训练提供先验，但不保证每次部署中隐藏属性都已知。**这同时是 GDN、其他递归状态模型和 TTT 都能解决的问题，不是 TTT 独有。**

flow matching 用于表示连续动作分布，并不自动证明物理环境可微，也不自动让 TTT 比 GDN 好。实际执行的动作不等于专家动作；只有获得可信动作纠正时，才能用它构造有任务意义的动作监督。只有传感后果时，应将物理预测作为明确的内层任务，并验证它能否改善未来动作。

### 为什么要从网络末端和元梯度推导？

令 $p_W(c,a)$ 是执行前上下文与动作条件下的物理后果预测，$v_W(q)$ 是未来某个固定输入上的 flow 速度，反馈残差 $r=p_W(c,a)-y$。忽略路由切换，用物理损失 $\frac12\|r\|^2$ 做一次小步更新后：

\[
\boxed{\Delta v_W(q)\approx-\eta\underbrace{J_Wv_W(q)J_Wp_W(c,a)^\top}_{\text{未来动作与物理反馈的交叉核}}r.}
\]

该式回答“这次观察能改变什么动作”。对应未来动作损失的一阶变化是

\[
\boxed{\Delta L_{\rm act}\approx-\eta\left\langle\nabla_WL_{\rm act},\nabla_WL_{\rm phys}\right\rangle.}
\]

物理预测更准并不保证动作更好：若两类梯度不对齐，更新可能无效甚至有害。端到端和元梯度的动机，是让模型学习**什么反馈更新会降低后续动作损失**，而非将局部专家输出拟合当作目的。小步近似不等于对完整非线性 flow 求解器或闭环回报的保证。若需动作损失严格相同的 TTT-E2E，必须有可靠动作标签；只有物理后果时，物理内损失与动作外损失不同，应明确说明。[TTT-E2E 原论文](https://arxiv.org/html/2512.23675)

### 与 GDN 的共同基础和区别

GDN 的矩阵状态在忽略归一化等实现细节时，令 $\bar S=\alpha S$，可以写成

\[
S^+=\bar S+\beta(v-\bar S k)k^\top,\qquad o=S^+q.
\]

其 delta 部分就是对线性预测误差 $\frac12\|\bar S k-v\|^2$ 的一步梯度更新。固定查询特征、同一读写输出且不计衰减时，一次写入对另一个查询的影响为

\[
\Delta o(q)=-\eta(q^\top k)(Sk-v).
\]

因此 GDN 也能在线纠错、接收真实反馈，也可以外层训练；TTT 的可研究区别不是“有梯度”或“有反馈”，而是其**非线性快参数的交叉核随快状态和路由变化**，是否在匹配成本下更适合所需适应。[Songlin Yang：DeltaNet Explained](https://sustcsonglin.github.io/blog/2024/deltanet-1/)、[苏剑林：线性注意力简史](https://kexue.fm/archives/11033)、[GDN 原论文](https://arxiv.org/html/2412.06464)。

### 一个确有严格结论的受限例子

用理想化一维接触模型表示“推力超过未知摩擦阈值 $\mu$ 才滑动”：

\[
d(a;\mu)=[a-\mu]_+.
\]

考虑受限线性状态读头 $f_0(a)+s^\top\phi(a)$。其中 $s\in\mathbb R^m$ 是可随物理环境变化的快状态；$f_0$ 和 $\phi$ 可是**任意共享非线性函数**，但不直接依赖未知 $\mu$ 或该快状态。

取 $n=m+2$ 个不同阈值 $\mu_1<\cdots<\mu_n$，动作探测点满足 $\mu_i<a_i<\mu_{i+1}$（最后一个 $a_n>\mu_n$）。真实值矩阵 $A_{ij}=[a_i-\mu_j]_+$ 是对角线均非零的下三角矩阵，故 $\operatorname{rank}(A)=n$。受限读头的输出矩阵为 $f_0\mathbf1^\top+\Phi S$，秩至多 $m+1<n$，因此无法同时精确表示这些环境；均匀平均平方误差至少为 $\sigma_{\min}(A)^2/n^2$。

另一方面，非线性快模型直接把 $\hat\mu$ 作为快状态：$f_{\hat\mu}(a)=[a-\hat\mu]_+$。它只需一个快参数即可表达该族物理关系。在无噪声且探测动作 $a>\max(\mu,\hat\mu)$ 时，观察 $y=a-\mu$，对平方误差做一步学习率为 1 的梯度更新恰好得到 $\hat\mu^+=\mu$。若双方状态预算要求相同，快模型可填充未使用的状态；这还不意味着总参数量或实际计算相同。

**整网反例：**一个 GDN 可以把 $\mu$ 存在状态里，再把读出的 $\mu$ 与 $a$ 一起送入共享非线性解码器，直接计算 $[a-\mu]_+$。这违反上述“快状态只线性影响最终输出”的限制，因而绕过该秩下界。真实 GDN 的多层结构、输入相关门控和非线性骨干都可能做到类似的事；此例只证明特定读头的表达差异，不是整个 GDN 或机器人控制的劣势证明。当前项目的快专家使用 tanh 而非该理想 ReLU，不能把此结论直接当成其数值结果。

**可辨识性：**若探测动作始终 $a\le\mu$，观测恒为 0，$\partial d/\partial\mu=0$，该反馈无法区分阈值。TTT 和 GDN 都无法从没有信息的记录中恢复摩擦；需要合适接触、足够激励或其他有效传感器。真实接触还存在噪声、离散模式、不可微边界及安全动作约束。

### 什么结果才支持我们的研究假设？

同一主干、信息、数据、动作表示、反馈时机和任务下，至少比较：标准 GDN；路由匹配的稀疏 GDN；线性快状态使用相同末端损失更新；非线性 Sparse TTT 使用同一末端损失更新。线性端到端梯度组是消融，不能冒称标准 gated-delta GDN。只有分开这些组，才可能判断收益来自反馈目标、路由还是非线性快状态。

当前九层 FP32 快状态为 **72 MiB/session**；top-4 只减少激活，不减少全部存储。GDN 需匹配实际状态预算，并把新增慢投影、路由、在线反馈前反向、重算、缓冲和训练计算全部计入。等状态字节不是等 FLOPs，更不是等设备延迟；应在多个预算点比较完整采样、反馈延迟、峰值显存及效果曲线。

具体可先测：重复接触、未知摩擦和材质切换下的未来动作损失和闭环成功率，报告反馈—动作梯度对齐、跨物体干扰、任务恢复、观测信息量和反馈噪声。若专家路由严格分离，两种稀疏状态机制都可以避免跨专家直接写入干扰，不能把这一性质归功于 TTT 独有。只有在同预算、统计稳定的实验里，非线性 TTT 在这些指标上优于适当的 GDN 及线性消融，才能支持该假设。

## 末端动作损失、真实反馈与多次更新

### 1. LingBot 的动作流和时间顺序

令机器人交互时间为 $t$，flow 时间为 $\tau$；两者不同。$c_t$ 只含执行动作前可见的图像、语言、机器人状态和合法历史。一次动作采样在固定快状态 $W_t$ 下，从噪声迭代得到动作 chunk；采样的去噪步骤不自动产生真实物理反馈，也不应自动把它们当成写入事件。

服务器本次测量使用的 `modeling_lingbot_vla_v2.py:788–794,908–911` 使用如下约定。给定动作标签 $a$ 和独立噪声 $\epsilon\sim\mathcal N(0,I)$，有

\[
x_\tau=(1-\tau)a+\tau\epsilon,\qquad u_\tau=\epsilon-a,
\qquad \widehat u_\tau=v_{\theta,W}(c_t,x_\tau,\tau).
\]

LingBot 从 $\tau=1$ 的噪声向 $\tau=0$ 积分。代码中的 `loss_type="fm"` 为逐元素 MSE，`"L1_fm"` 为逐元素 L1；实验应使用所测 checkpoint / 配置的实际选项，不能一概写成 MSE。[LingBot-VLA 2.0 论文](https://arxiv.org/abs/2607.06403)、[LeRobot 的 LingBot 配置说明](https://huggingface.co/docs/lerobot/main/en/lingbot_vla_v2)。

执行命令后，才获得物理反馈 $y_{t+1}$；$a_t^{\rm exec}$ 表示实际执行并对齐到模型动作表示的**命令**，不等同于测量到的关节位置 $s_{t+1}$。动作维、归一化、时间戳、控制周期和实际执行的 chunk 部分都需要对齐。

### 2. 方案 A：有可信动作标签时，动作损失端到端更新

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

### 3. 方案 B：只有真实物理后果，没有理想动作标签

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

### 4. 多次更新的精确元梯度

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
