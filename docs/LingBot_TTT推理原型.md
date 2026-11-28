# LingBot-VLA2 token-routed TTT 推理侧路原型

目的仅为比较真实模型层间调用的采样与合成更新成本；随机初始化的侧路没有联合预训练，不代表物理能力或机器人动作质量。

## 语义

- 保留 LingBot 动作 MoE 与共享专家；在选定动作层的 MoE 输出上加一个可配置 `scale` 的快专家残差。`scale=0` 原封不动返回原输出，是功能性对照，且不会计算 TTT；`scale!=0` 确实计算非零侧路。
- 从 LingBot MoE 返回的 `router_logits` 重建原 sigmoid/softmax、修正偏置、top-k、归一化和 scaling，并重新执行 top-k；在没有选分边界平票等不稳定情况时按原规则重构选择，但没有直接捕获原 indices 或共用原 dispatch；实际耗时包含重复路由，平票时应单独验证。对输入每个 token 读取 top-k 的快专家，模型 hidden（当前默认 768）通过投影到 d=128，再将残差映射回原 hidden。
- 每个 session、每个插入层独立保存 W1 `[B,E,D,H]` 和 W2 `[B,E,H,D]`。token 路由为 `[B,T,K]`，相同 session 不同 token 对同一 expert 读取同一个 fast state，不将 T 维展成独立 session。
- 为支持 reset，原型额外保留 W1/W2 初始副本；因此内存占用高于只计当前 fast state 的理论容量。
- `backend=tilelang` 调用两次 TileLang BMM，但 PyTorch 仍负责路由重建、状态按 token gather、转型、投影和加权；多个 token 命中同一 expert 会重复物化状态。`backend=tilelang_direct` 是仅支持推理的实验分支：直接从每 session 的原始 bank 索引专家，避免 per-token 权重 gather，使用三次 TileLang kernel 计算快专家和合并；仍保留 PyTorch 投影、路由及状态包装。该分支不支持训练或元梯度。
- 每次模型采样期间 fast state 只读、保持原值，不在 10 次去噪中执行物理更新。多线程或 stream 必须由上层保证不并发写，状态关联和连续 action/event 需要集成方管理。

## 合成反馈更新

`physical_feedback(bank,q,indices,gates,target,valid,lr,event_id)` 是独立且同步的 PyTorch 参考实现，不是 TileLang 写入 kernel：每个 token 的 selected fast expert 组成共享预测，再对有效 token 的均值 MSE 使用解析梯度，对重复专家按 token 进行 `index_add_` 聚合。无效 token 的 NaN 被屏蔽；校验索引范围、单 token 重复 expert、有效值和单调事件编号；同一 event 编号不能重放。GPU 上 `index_add_` 的相同 expert 聚合顺序可能不固定，不宣称逐位确定性。

`handle.prepare_synthetic_feedback(tokens=51)` 在计时外生成固定合成 latent 输入，随后 `handle.feedback_synthetic(...)` 可在已完成采样的间隔显式提交一次非零事件，以衡量 write+sampling 开销。它不是机器人实际传感反馈；多层先阶段化计算再统一提交，避免后层校验失败导致前层状态部分更新。适配机器人真实 feedback、session 身份绑定、异步状态一致性和经过更新的高阶训练梯度尚未完成。

仅 hook 内同一 expert 域上的私有 top-k 路由可使用 `trusted_route=True`；外部公开 `token_read(...backend="tilelang_direct")` 强制启用异步 GPU 索引范围校验，不能接受调用方自称 trusted。正式 compile 采样时 `track_reads=False,capture_feedback=False`，避免 Python 可变计数和捕获导致重复 Dynamo 守卫失效；不要在每次计时前重建 bank。TileLang Python 包装仍可能出现 Dynamo graph break，应根据实际 compile 日志和数值检查报告，不能仅靠 CPU 仿真认定 GPU 整图已编译。`track_reads=True` 仅用于独立 smoke 检查，`capture_feedback=True` 会捕获最后一步 query，仅用于独立诊断。

## 使用

`attach(model, SimpleNamespace(layers=[0,4,8,12,16,20,24,28,32], batch=1, d=128, h=256, scale=.1, seed=123, backend='tilelang'))` 在 36 个 action `Qwen2TokenMoeBlock` 上按选择注册 hook，返回包含 `reset()`、`close()` 的 handle。不能与真实机器人动作闭环混用或将输出当经过训练的动作策略。`backend='torch'` 仅用于测试与对照。

CPU 测试覆盖 zero gate、非零 read、状态冻结、原 router 语义、聚合梯度、无效输入和 session 隔离；A100 GPU 测试包含 `[2,51,4]` 路由、两 session、重复 expert、TileLang vs BF16 torch 与 feedback/autograd。完整模型性能依赖实际 LingBot 与硬件，应单独测真实路径，不能从这些单元测试推导。
