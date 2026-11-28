"""Single-process, differentiable causal sparse fast-weight TTT reference.

This is a small systems/semantics reference, not a pretrained robot policy.
The inputs stand for already-encoded observations, executed actions, and
observed transition targets. State writes are functional dense scatters, not a
production sparse implementation. See README.md for the contract.
"""
from dataclasses import dataclass

import torch
from torch import nn

from sparse_ttt.ops.sparse_ttt.naive import physical_inner_grads


@dataclass(frozen=True)
class FastState:
    w1: torch.Tensor  # [sessions, experts, width, hidden]
    w2: torch.Tensor  # [sessions, experts, hidden, width]
    version: torch.Tensor  # [sessions], increments on valid commits


@dataclass(frozen=True)
class PendingTransition:
    context: torch.Tensor  # information available before outcome
    action: torch.Tensor  # actual executed action, not future target
    indices: torch.Tensor  # write routing, chosen without the outcome
    gates: torch.Tensor  # sigmoid-selected scores, including for top-1
    active: torch.Tensor  # lanes with valid pre-outcome inputs/executed action
    version: torch.Tensor  # snapshot at action time
    grad_enabled: bool  # whether begin_transition recorded its computation graph


class SparseTTTReference(nn.Module):
    def __init__(self, width=8, hidden=16, experts=4, topk=2, sensor_dim=3, lr=0.05):
        super().__init__()
        if min(width, hidden, experts, topk, sensor_dim) < 1 or topk > experts or lr <= 0:
            raise ValueError('positive dimensions and learning rate required; topk <= experts')
        self.width, self.hidden, self.experts, self.topk = width, hidden, experts, topk
        self.sensor_dim, self.lr = sensor_dim, lr
        # Slow parameters, shared across sessions.
        self.router = nn.Linear(width, experts)
        self.query_action = nn.Linear(2 * width + 1, width)
        self.query_physical = nn.Linear(2 * width, width)
        self.base_action = nn.Linear(2 * width + 1, width)
        self.action_head = nn.Linear(width, width, bias=False)
        self.physical_head = nn.Linear(width, sensor_dim)
        # Learnable initial state; independently materialized per session.
        self.w0_1 = nn.Parameter(torch.randn(experts, width, hidden) / width**0.5)
        self.w0_2 = nn.Parameter(torch.randn(experts, hidden, width) / hidden**0.5)

    def initial_state(self, sessions):
        if sessions < 1:
            raise ValueError('sessions must be positive')
        return FastState(
            self.w0_1.unsqueeze(0).expand(sessions, -1, -1, -1).clone(),
            self.w0_2.unsqueeze(0).expand(sessions, -1, -1, -1).clone(),
            torch.zeros(sessions, dtype=torch.long, device=self.w0_1.device),
        )

    def reset(self, state, reset_mask):
        """Reset selected lanes only; retain W0 gradient in exact-meta mode."""
        self._check_mask(reset_mask, state)
        initial = self.initial_state(state.w1.shape[0])
        mask = reset_mask[:, None, None, None]
        # Increment the generation: resetting to zero could accept an old pending
        # transition also created at version zero (an ABA/version-reuse bug).
        return FastState(torch.where(mask, initial.w1, state.w1),
                         torch.where(mask, initial.w2, state.w2),
                         state.version + reset_mask.long())

    def _check_mask(self, mask, state):
        if mask.dtype != torch.bool or mask.shape != state.version.shape or mask.device != state.version.device:
            raise ValueError('mask must be boolean [sessions] on the state device')

    def _mask_session(self, value, active):
        mask=active.reshape(active.shape[0],*([1]*(value.ndim-1)))
        return torch.where(mask,value,torch.zeros_like(value))

    def _validate_active_inputs(self, active, *values, message):
        if any(not torch.isfinite(value[active]).all() for value in values):
            raise ValueError(message)

    def router_logits(self, context):
        return self.router(context)

    def route(self, context):
        """Hard top-k indices; selected sigmoid gate remains differentiable for k=1."""
        logits = self.router_logits(context)
        selected_logits, indices = torch.topk(logits, self.topk, dim=-1, sorted=True)
        return indices, torch.sigmoid(selected_logits)

    def _selected(self, state, indices):
        rows = torch.arange(state.w1.shape[0], device=indices.device)[:, None]
        return state.w1[rows, indices], state.w2[rows, indices]

    def _scatter_selected(self, state, indices, next1, next2, active):
        idx1 = indices[:, :, None, None].expand(-1, -1, self.width, self.hidden)
        idx2 = indices[:, :, None, None].expand(-1, -1, self.hidden, self.width)
        return state.w1.scatter(1, idx1, next1), state.w2.scatter(1, idx2, next2)

    @staticmethod
    def _expert(query, w1, w2, gates):
        hidden = torch.tanh(torch.einsum('bd,bkdh->bkh', query, w1))
        value = torch.einsum('bkh,bkhd->bkd', hidden, w2)
        return (value * gates.unsqueeze(-1)).sum(dim=1)

    def action_field(self, context, noisy_action, tau, state, route=None, active=None):
        """A slow base field plus fast residual, with optional padded lanes."""
        if active is None:
            active = torch.ones_like(state.version, dtype=torch.bool)
        self._check_mask(active, state)
        if context.shape != (state.w1.shape[0], self.width) or noisy_action.shape != context.shape:
            raise ValueError('context and noisy_action must be [sessions, width]')
        if tau.shape != (state.w1.shape[0], 1):
            raise ValueError('tau must be [sessions, 1]')
        self._validate_active_inputs(active,context,noisy_action,tau,
                                     message='active action-field inputs must be finite')
        context = self._mask_session(context,active)
        noisy_action = self._mask_session(noisy_action,active)
        tau = self._mask_session(tau,active)
        if route is None:
            route = self.route(context)
        indices, gates = route
        gates = self._mask_session(gates,active)
        x = torch.cat((context, noisy_action, tau), dim=-1)
        q = torch.tanh(self.query_action(x))
        selected1, selected2 = self._selected(state, indices)
        selected1 = self._mask_session(selected1,active)
        selected2 = self._mask_session(selected2,active)
        field = self.base_action(x) + self.action_head(self._expert(q, selected1, selected2, gates))
        return self._mask_session(field,active)

    def action_flow(self, context, initial_noise, state, steps=4, active=None):
        """Euler action generation; route and state are fixed during denoising."""
        if steps < 1:
            raise ValueError('steps must be positive')
        if active is None:
            active = torch.ones_like(state.version, dtype=torch.bool)
        self._check_mask(active, state)
        if context.shape != (state.w1.shape[0], self.width) or initial_noise.shape != context.shape:
            raise ValueError('context and initial_noise must be [sessions, width]')
        self._validate_active_inputs(active,context,initial_noise,
                                     message='active context and initial_noise must be finite')
        safe_context = self._mask_session(context,active)
        route = self.route(safe_context)
        result = self._mask_session(initial_noise,active)
        for i in range(steps):
            tau = torch.full((context.shape[0], 1), i / steps,
                             dtype=context.dtype, device=context.device)
            result = result + self.action_field(safe_context, result, tau, state, route, active) / steps
        return result

    def begin_transition(self, context, executed_action, state, active):
        """Record pre-outcome inputs and routing. No observed outcome is accepted."""
        self._check_mask(active, state)
        if context.shape != (state.w1.shape[0], self.width) or executed_action.shape != context.shape:
            raise ValueError('context and executed_action must be [sessions, width]')
        self._validate_active_inputs(active,context,executed_action,
                                     message='active context and executed_action must be finite')
        safe_context = self._mask_session(context,active)
        safe_action = self._mask_session(executed_action,active)
        indices, gates = self.route(safe_context)
        return PendingTransition(safe_context.clone(), safe_action.clone(), indices, gates,
                                 active.clone(), state.version.clone(), torch.is_grad_enabled())

    def _inner_grads(self, q, w1, w2, gates, target, effective, exact_meta):
        return physical_inner_grads(q, w1, w2, gates, self.physical_head.weight,
                                    self.physical_head.bias, target, effective)

    def _selected_update(self, q, w1, w2, gates, target, effective, exact_meta):
        mask = effective[:, None, None, None]
        safe_w1 = torch.where(mask, w1, torch.zeros_like(w1))
        safe_w2 = torch.where(mask, w2, torch.zeros_like(w2))
        prediction, loss, grad1, grad2 = self._inner_grads(
            q, safe_w1, safe_w2, gates, target, effective, exact_meta)
        return w1 - self.lr * grad1, w2 - self.lr * grad2, prediction, loss

    def _transition_validation(self, state, pending, feedback_valid, observed_outcome):
        effective = pending.active & feedback_valid
        if ((state.version != pending.version) & effective).any():
            raise ValueError('stale transition: state advanced or reset after action')
        if not effective.any():
            return effective, False
        if not torch.isfinite(observed_outcome[effective]).all():
            raise ValueError('valid observed_outcome must be finite')
        return effective, True

    def commit(self, state, pending, observed_outcome, *, feedback_valid=None, exact_meta=False):
        """Consume real feedback once; stale versions are rejected, not reordered.

        Invalid lanes ignore their outcome, even if it is NaN. In exact_meta
        mode retain the inner-gradient graph; online mode detaches the committed
        state because its lifetime is inference, not an outer training graph.

        Caller must keep batch lanes fixed and return pending to its originating
        state lineage, with unchanged slow parameters since begin_transition.
        The local version is not a globally unique session/model identifier;
        this prototype cannot detect cross-state or changed-parameter misuse.
        The state, pending and feedback tensors must not be mutated concurrently
        or on other streams while validation and commit are in progress.
        """
        if torch.is_inference_mode_enabled():
            raise ValueError('commit requires autograd; use no_grad, not inference_mode')
        if observed_outcome.shape != (state.w1.shape[0], self.sensor_dim):
            raise ValueError('observed_outcome must be [sessions, sensor_dim]')
        if feedback_valid is None:
            feedback_valid = pending.active
        self._check_mask(feedback_valid, state)
        effective, has_feedback = self._transition_validation(state,pending,feedback_valid,observed_outcome)
        if not has_feedback:
            return state, None, torch.zeros_like(state.version, dtype=state.w1.dtype)
        # Even with a frozen router, context/action can come from trainable
        # encoders. Reusing an event captured under no_grad silently truncates
        # those upstream paths, so never call that exact meta-learning.
        if exact_meta and not pending.grad_enabled:
            raise ValueError('exact_meta requires begin_transition with gradient tracking enabled')
        if exact_meta and (not state.w1.requires_grad or not state.w2.requires_grad):
            raise ValueError('exact_meta requires graph-connected fast initial state')
        # enable_grad allows inference callers to wrap surrounding action reads in no_grad.
        with torch.enable_grad():
            if exact_meta:
                w1, w2 = state.w1, state.w2
            else:
                w1 = state.w1.detach().requires_grad_(True)
                w2 = state.w2.detach().requires_grad_(True)
            working = FastState(w1, w2, state.version)
            selected1, selected2 = self._selected(working, pending.indices)
            q = torch.tanh(self.query_physical(torch.cat((pending.context, pending.action), dim=-1)))
            next1, next2, prediction, per_session_loss = self._selected_update(
                q, selected1, selected2, pending.gates, observed_outcome, effective, exact_meta)
            out1, out2 = self._scatter_selected(working, pending.indices, next1, next2, effective)
            if not exact_meta:
                out1, out2 = out1.detach(), out2.detach()
            return FastState(out1, out2, state.version + effective.long()), prediction, per_session_loss


class SparseTTTLayer(SparseTTTReference):
    """Causal reference, with explicit optional TileLang BMM composition.

    The analytic backends use explicit physical gradients and selected-state
    updates. Their TileLang candidate covers multiple update stages, while
    routing, masking, scatter and parts of the backward remain PyTorch. CUDA
    kernels have not been validated on an A100.
    `emulated` runs the same wrapper graph on CPU, never a fallback.
    """

    def __init__(self, *args, backend='eager', compute_dtype=None, **kwargs):
        if backend not in ('eager', 'tilelang', 'emulated', 'eager_analytic',
                           'emulated_analytic', 'tilelang_analytic', 'eager_native',
                           'emulated_native', 'tilelang_native'):
            raise ValueError('unknown expert/update backend')
        if compute_dtype is not None and compute_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise ValueError('compute_dtype must be None or a supported real floating dtype')
        if backend.startswith('tilelang') and compute_dtype not in (None, torch.float16, torch.bfloat16):
            raise ValueError('tilelang compute_dtype must be None, float16, or bfloat16')
        if backend.endswith(('_analytic', '_native')) and compute_dtype not in (None, torch.float16, torch.bfloat16):
            raise ValueError('analytic/native compute_dtype must be None, float16, or bfloat16')
        super().__init__(*args, **kwargs)
        self.backend = backend
        self.compute_dtype = compute_dtype

    def router_logits(self, context):
        if not self.backend.endswith('_native'):
            return super().router_logits(context)
        from sparse_ttt.backends.tilelang.route_kernel import router_linear
        backend = self.backend.removesuffix('_native')
        return router_linear(context, self.router.weight, self.router.bias, backend=backend)

    def _mask_session(self, value, active):
        if not self.backend.endswith('_native'):
            return super()._mask_session(value,active)
        from sparse_ttt.backends.tilelang.packing_kernel import mask_session
        return mask_session(value,active,backend=self.backend.removesuffix('_native'))

    def _validate_active_inputs(self, active, *values, message):
        if not self.backend.endswith('_native'):
            return super()._validate_active_inputs(active,*values,message=message)
        from sparse_ttt.backends.tilelang.validation_kernel import validate_finite_sessions
        return validate_finite_sessions(active,*values,backend=self.backend.removesuffix('_native'),message=message)

    def route(self, context):
        if not self.backend.endswith('_native'):
            return super().route(context)
        from sparse_ttt.backends.tilelang.route_kernel import route_topk
        return route_topk(self.router_logits(context), self.topk,
                          backend=self.backend.removesuffix('_native'))

    def _selected(self, state, indices):
        if not self.backend.endswith('_native'):
            return super()._selected(state, indices)
        from sparse_ttt.backends.tilelang.state_io_kernel import selected_gather_pair
        backend = self.backend.removesuffix('_native')
        return selected_gather_pair(state.w1, state.w2, indices, backend=backend)

    def _scatter_selected(self, state, indices, next1, next2, active):
        if not self.backend.endswith('_native'):
            return super()._scatter_selected(state, indices, next1, next2, active)
        from sparse_ttt.backends.tilelang.state_io_kernel import selected_scatter_pair
        backend = self.backend.removesuffix('_native')
        return selected_scatter_pair(state.w1, state.w2, indices, next1, next2, active, backend=backend)

    def _transition_validation(self, state, pending, feedback_valid, observed_outcome):
        if not self.backend.endswith('_native'):
            return super()._transition_validation(state,pending,feedback_valid,observed_outcome)
        from sparse_ttt.backends.tilelang.validation_kernel import validate_transition
        from sparse_ttt.backends.tilelang.packing_kernel import combine_valid
        backend = self.backend.removesuffix('_native')
        has_feedback = validate_transition(state.version,pending.version,pending.active,
                                           feedback_valid,observed_outcome,backend=backend)
        return combine_valid(pending.active,feedback_valid,backend=backend), has_feedback

    def _expert(self, query, w1, w2, gates):
        if self.backend.endswith('_native'):
            from sparse_ttt.backends.tilelang.expert_read_kernel import expert_read_native
            return expert_read_native(query, w1, w2, gates,
                                      backend=self.backend.removesuffix('_native'),
                                      compute_dtype=self.compute_dtype)
        read_backend = self.backend.removesuffix('_analytic').removesuffix('_native')
        if read_backend == 'eager' and self.compute_dtype is None:
            return SparseTTTReference._expert(query, w1, w2, gates)
        if read_backend == 'tilelang':
            from sparse_ttt.backends.tilelang import expert_read
            return expert_read(query, w1, w2, gates, backend='tilelang',
                               compute_dtype=self.compute_dtype)
        # Mixed-precision reference mirrors the backend cast boundaries.
        batch, topk, width, hidden = w1.shape
        q = query[:, None].expand(-1, topk, -1).reshape(batch*topk, 1, width)
        a = w1.reshape(batch*topk, width, hidden)
        b = w2.reshape(batch*topk, hidden, width)
        if self.compute_dtype is not None:
            q, a, b = (x.to(self.compute_dtype) for x in (q,a,b))
        if read_backend == 'emulated':
            from sparse_ttt.backends.tilelang import routed_bmm
            value = routed_bmm(torch.tanh(routed_bmm(q,a,backend='emulated')), b, backend='emulated')
        else:
            value = torch.bmm(torch.tanh(torch.bmm(q,a)),b)
        return (value.reshape(batch,topk,width).to(query.dtype)*gates.unsqueeze(-1)).sum(dim=1)

    def _selected_update(self, q, w1, w2, gates, target, effective, exact_meta):
        if self.backend.endswith(('_analytic', '_native')):
            from sparse_ttt.backends.tilelang.physical_update import physical_update_tiled
            update_backend = self.backend.removesuffix('_analytic').removesuffix('_native')
            return physical_update_tiled(
                q, w1, w2, gates, self.physical_head.weight, self.physical_head.bias,
                target, effective, self.lr, backend=update_backend,
                compute_dtype=self.compute_dtype)
        return super()._selected_update(q, w1, w2, gates, target, effective, exact_meta)

    def _inner_grads(self, q, w1, w2, gates, target, effective, exact_meta):
        if self.backend == 'eager' and self.compute_dtype is None:
            return super()._inner_grads(q,w1,w2,gates,target,effective,exact_meta)
        # Correctly differentiate across the mixed-precision cast boundaries.
        prediction = self.physical_head(self._expert(q,w1,w2,gates))
        safe_target = torch.where(effective[:,None],target.detach(),torch.zeros_like(target))
        residual = torch.where(effective[:,None],prediction-safe_target,torch.zeros_like(prediction))
        loss = 0.5*residual.square().mean(dim=-1)
        g1,g2 = torch.autograd.grad(loss.sum(),(w1,w2),create_graph=exact_meta)
        return prediction,loss,g1,g2
