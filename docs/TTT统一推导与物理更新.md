# 从 Delta Rule 到物理反馈 TTT：一条推导主线

更新：2026-11-26。本文把每种方法的**记忆函数、写入损失、读取函数**放在同一框架下。目的是固定首版算子语义，不预设 TTT 在机器人上胜过 GDN。

## 1. 先从线性注意力开始

先忽略 softmax、归一化与位置编码。历史键值 $(k_i,v_i)$ 的线性注意力为

\[
o_t=\sum_{i\le t}v_i(k_i^\top q_t)
=\underbrace{\left(\sum_{i\le t}v_i k_i^\top\right)}_{S_t}q_t,
\qquad S_t=S_{t-1}+v_tk_t^\top. \tag{1}
\]

这一步只利用矩阵乘法结合律，将历史压进固定大小的矩阵。现在换一个视角：把 $S$ 当作预测器 $f_S(k)=Sk$，上式的写入等价于对下面的无界内积损失做一步学习率为 1 的梯度下降：

\[
\ell_t(S)=-v_t^\top Sk_t,\qquad
S_t=S_{t-1}-\nabla_S\ell_t=S_{t-1}+v_tk_t^\top. \tag{2}
\]

**关键变化不是“用了训练”这件事，而是选择什么预测器、损失和优化器。** 这正是苏剑林的[《线性注意力简史》](https://kexue.fm/archives/11033/comment-page-1)和 Songlin Yang 的 [DeltaNet Explained Part I](https://sustcsonglin.github.io/blog/2024/deltanet-1/) 中将线性注意力理解为在线学习的切入点。

## 2. 换损失：从累加到纠错

用下界为零的平方误差替换式 (2)，得

\[
\ell_t(S)=\tfrac12\|Sk_t-v_t\|^2,\qquad
S_t=S_{t-1}+\beta_t\underbrace{(v_t-S_{t-1}k_t)}_{\text{当前误差}}k_t^\top. \tag{3}
\]

这就是 DeltaNet 的线性回归 / delta 更新。将 $\bar S_{t-1}=\alpha_tS_{t-1}$ 先衰减，再代入式 (3)，就得到常见的 GDN 形式：

\[
S_t=\bar S_{t-1}+\beta_t(v_t-\bar S_{t-1}k_t)k_t^\top. \tag{4}
\]

所以 **GDN 本来就是一种在线梯度更新形式**；不能说 TTT 的优势是“能够依据预测误差更新”。区别应当落在预测器、损失、路由、状态预算和系统效率上。具体门控及归一化以前向实现为准，式 (4) 是忽略这些细节的递推骨架。出处：[苏剑林：除旧而迎新](https://kexue.fm/archives/11033/comment-page-3)、[Songlin Yang：DeltaNet 推导](https://sustcsonglin.github.io/blog/2024/deltanet-1/)、[FLA 递推参考](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/naive.py)。

式 (3) 对状态 $S$ 是仿射的：$S_t=S_{t-1}(I-\beta_tk_tk_t^\top)+\beta_tv_tk_t^\top$。这使 DeltaNet 可以进一步推导块内算法；并非只要写出 TTT 梯度就自动得到同样的并行化。见 [DeltaNet Explained Part II](https://sustcsonglin.github.io/blog/2024/deltanet-2/)。

## 3. 换预测器和目标：几种 TTT 到底区别在哪里

统一写成 $W^+=\operatorname{Update}(W,\nabla_W\ell_{\mathrm{in}})$，之后用 $f_W$ 读取。下表省略具体归一化、门控和优化器细节：

| 方法 | 快状态 / 读取 | 写入目标与调度 | 真正改变的地方 |
|---|---|---|---|
| DeltaNet / GDN | 线性矩阵 $S$，读 $Sq$ | 平方误差；逐 token 递推，GDN 加衰减 | 线性状态映射和纠错结构 |
| TTT-KVB | 神经网络 $f_W(q)$ | 层内 $\|f_W(k)-v\|^2$，可分块 | 快状态是非线性预测器 |
| LaCT | 每层非线性 SwiGLU 快状态 | 通常为负内积 $-v^\top f_W(k)$，chunk 内旧状态读、边界聚合更新；可配动量/Muon | 大块计算与较大的非线性状态，不是逐 token 递推的精确重排 |
| TTT-MoE | 稀疏专家，各层有各自快状态池 | 将层内 fast-weight 读写按专家路由，分块更新 | 每次只激活部分专家；总状态仍可能随专家数增长 |
| uTTT-MoE | 各层共享快状态专家池 | 块内各层读取块初状态；跨层写入在边界合并 | 改变快状态在深度维的所有权 |
| TTT-E2E | Transformer 中选定的 MLP 参数 | 内层直接最小化网络末端 next-token 损失，外层对训练过程求导 | 内层任务目标直达网络输出，不是层内 K/V 代理目标 |
| 本项目 V1 | session 私有的 tanh 双层专家 | 已执行动作预测真实物理反馈的 MSE；逐次反馈写入；外层留作后续动作任务 | 明确物理因果监督，当前是局部物理辅助目标而非原论文 TTT-E2E |

LaCT 原文的背景段以 MSE 介绍一般 TTT；其实际内积关联目标见 [uTTT 论文第 2 节](https://arxiv.org/html/2610.05484)，LaCT 的架构与大块取舍见 [Test-Time Training Done Right](https://arxiv.org/html/2505.23884)。TTT-E2E 的原文明确对比层内重建目标和网络末端任务目标：[End-to-End TTT，第 2.4 节](https://arxiv.org/html/2512.23675)。这些方法都可对内层更新求外层导数；“可元学习”也不构成某一方法的独占性质。

## 4. 最小物理形式：把 $(k,v)$ 换成真实交互

时间 $t$ 表示机器人实际交互时间。$c_t$ 只含当前可用历史，$a_t$ 是**实际执行**的动作，$y_{t+1}$ 是执行后才到达的反馈；先使用 $W_t$ 生成动作，再在反馈到达后更新。首版固定如下：

\[
\begin{aligned}
z_{t,e}&=A_{t,e}^\top x_t,\qquad h_{t,e}=\tanh z_{t,e},\quad x_t=\tanh Q_\theta[c_t;a_t],\\
\hat y_{t+1}&=P_\theta\sum_{e\in\mathcal E_t}g_{t,e}B_{t,e}^{\top}h_{t,e}+b_\theta,\\
r_t&=\hat y_{t+1}-\operatorname{sg}(y_{t+1}),\qquad
\ell_{\mathrm{phys},t}=\tfrac{1}{2p}\|r_t\|^2,\\
W_{t+1,e}&=W_{t,e}-\eta\nabla_{W_{t,e}}\ell_{\mathrm{phys},t}\quad(e\in\mathcal E_t),
\qquad W_{t+1,e}=W_{t,e}\quad(e\notin\mathcal E_t).
\end{aligned} \tag{5}
\]

其中 $A_e\in\mathbb R^{d\times h}$、$B_e\in\mathbb R^{h\times d}$，$W_e=(A_e,B_e)$，$p$ 是反馈维数，$\operatorname{sg}$ 只停止监督目标的梯度。query、gate、物理头和初始化均可在外层收到梯度；单步内层偏导计算时 $x_t$ 等事件输入视作固定，但**外层对更新求导时其上游计算图不能截断**。top-k 集合在当前分段导数内固定，选中 gate 可导；边界处不可当成普通光滑函数。

一个 session 的专家先合并输出、再计算一个误差 $r_t$，不是各专家分别计算 MSE。不同 session 的 $(A,B)$ 分开；所有状态都占内存，稀疏选择不等于总状态存储稀疏。无效反馈不得写入；慢参数在 `begin_transition` 与 `commit` 之间保持不变。现有实现还要求固定 batch lane 和单一 state lineage，不能仅凭 version 检查跨 session 误提交；详见项目 README。

## 5. 非线性快权重到底多了什么？看一次写入对未来读取的影响

记物理预测为 $p_W(x)$，动作模型在某个固定输入上的读出为 $a_W(q)$，其输出维数可不同。事件中令 $G=\nabla_W\ell_{\rm phys}(W)=J_p(W)^\top r/p$，忽略由外部变化引发的路由切换。由微积分基本定理，**下面是精确恒等式**：

\[
a_{W-\eta G}(q)-a_W(q)
=-\frac{\eta}{p}\underbrace{\left[\int_0^1J_a(W-s\eta G)\,ds\right]J_p(W)^\top}_{\text{沿更新路径的交叉切线核}}r. \tag{6}
\]

小步近似只需把积分中的 $J_a$ 换为 $J_a(W)$。它说明：**一条物理预测误差能否影响另一时刻的动作，取决于两者对快权重的导数是否对齐**。这比笼统说“非线性网络能学习物理”更具体；它仍是一条假设和待测量量，不是性能证明。

对标量且读写都使用 $f_S(x)=Sx$ 的线性形式，$J_f(q)J_f(k)^\top=(q^\top k)I$，式 (6) 精确退化为普通 delta 的键相似度核。线性是对**状态**而言；慢网络仍可对输入做复杂非线性变换，因此“线性状态”不意味着整个 GDN 网络只能表示线性物理。

对本项目选用的双层专家，在固定输入、固定路由、gate 不依赖快权重的条件下，可以把近似的交叉核进一步写出来。设动作读入为 $x_a$、物理写入为 $x_p$，动作头为 $C$、物理头为 $P$，$h_{a,e}=\tanh(A_e^\top x_a)$、$s_{a,e}=1-h_{a,e}^2$，物理侧同理，则

\[
K_{ap}=\sum_{e\in\mathcal E_a\cap\mathcal E_p}g^a_e g^p_e\;C
\left[(h_{a,e}^\top h_{p,e})I
+(x_a^\top x_p)B_e^\top\operatorname{diag}(s_{a,e}\odot s_{p,e})B_e\right]P^\top. \tag{7}
\]

两个项分别来自 $B_e$ 和 $A_e$ 的梯度；只由**同一 session 中读写共同选中的专家**贡献。式 (7) 比式 (3) 的核具有状态依赖和非线性特征，但也可能因路由不重叠而不传递信息、因饱和或冲突而恶化。它只描述一次固定读出的局部变化，不自动等价于整个 flow 求解器或闭环回报的变化。

核对记录：一个 CPU FP64 随机形状样例中，将式 (7) 与 PyTorch 分别对 $A,B$ 求读写 Jacobian 后的矩阵乘积比较，最大绝对误差为 $2.8\times10^{-16}$。这是单样例代数检查，不是 GPU kernel 或物理任务验证。

## 6. 何时一次更新真的有利于未来动作？

令未来动作损失在同一快权重附近为 $L_{\rm act}(W)$，$G_{\rm act}=\nabla_W L_{\rm act}$。如果在该邻域 $L_{\rm act}$ 的梯度为 $L$-Lipschitz，则下降引理给出

\[
L_{\rm act}(W-\eta G)-L_{\rm act}(W)
\le -\eta\langle G_{\rm act},G\rangle+\tfrac{L\eta^2}{2}\|G\|^2. \tag{8}
\]

因此若 $\langle G_{\rm act},G\rangle>0$ 且 $0<\eta<2\langle G_{\rm act},G\rangle/(L\|G\|^2)$，一次更新使该固定未来样本的损失下降；实际模型需满足所用邻域的光滑假设并固定相应路由。若内积非正，缩小学习率也不能由该上界保证收益。物理反馈 MSE 是否有用，首先要测**物理更新梯度与未来动作梯度的对齐**、误差噪声和稳定性；GDN 也可以利用同样的真实反馈输入，必须公平对比。

## 7. 训练时需要的元梯度

对式 (5) 的一次更新记 $W^+=W-\eta G(W,\theta)$，其上游梯度为 $u=\nabla_{W^+}L_{\rm outer}$，则

\[
\bar W=u-\eta\left(\frac{\partial G}{\partial W}\right)^\top u,
\qquad
\bar\theta=\bar\theta_{\rm direct}
-\eta\left(\frac{\partial G}{\partial\theta}\right)^\top u. \tag{9}
\]

真实反馈作为 target 固定，$x$、gate、$P$、初始权重等的上游路径仍需保留。多事件对每次更新反向传递；首版固定 $\eta$，若以后将其设为可训练，还要计算 $\bar\eta=-\langle u,G\rangle$ 并处理多事件累加。式 (9) 是普通**一次外层元梯度**；继续对该 backward 求梯度是更高阶能力，必须单列验证。

内层误差由所有选中专家相加后得到，因此 Hessian 含跨专家项。把每个专家当作独立 MSE 求梯度，或在元梯度中忽略这些交叉项，会改变算法。展开的专家梯度和 HVP 见 [数学方案对比](数学方案对比.md)；该文中还列出了状态 mask、chunk 与有限差分约束。

## 8. 实现和实验约定

1. 首版以式 (5) 为待验证设计，不宣称等价于 TTT-E2E 或已经完成机器人模型预训练；流匹配时间 $\tau$ 与物理交互时间 $t$ 不同，去噪过程只读状态。
2. 先让 FP64 参考与有限差分覆盖联合残差、完整元梯度和两次事件；再检查同 dtype 的目标设备 kernel。`W0` 的单一方向有限差分不足以验证所有慢参数。
3. 单事件因果实时路径与冻结 chunk 路径分开定义；后者用块开始状态汇总梯度，通常不等于逐事件更新。
4. 比较 GDN / TTT 时控制相同 backbone、物理输入与目标，分别对齐状态字节、激活计算与反馈延迟，报告结果曲线，不预设赢家。
