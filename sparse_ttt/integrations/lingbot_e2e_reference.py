"""Differentiable LingBot action-MoE sidecar: experimental eager reference.

Requires custom route export in an isolated LingBot checkout. This is not the optimized
TileLang inference operator. Fast states are functional tensors, no values are
detached between inner and outer objectives, and top-k indices are piecewise
constant while the exported gate values remain differentiable. The sidecar is
session-local and its state binding is not thread-safe. Activation checkpointing
must not rerun hooks after a state-binding scope has ended.

The physical head consumes a complete model velocity output and the *executed*
action, not a local fast-expert target. It is newly initialized and has not been
trained or validated on physical robot data. Measured feedback and masks must be
explicitly supplied by the caller and time-aligned with executed actions.
"""
from contextlib import contextmanager
import math

import torch
from torch import nn
from torch.nn import functional as F


def token_routed_read(query, indices, gates, w1, w2):
    """Functional FP32/FP64 read, preserving gates and both state derivatives."""
    if query.ndim != 3 or indices.ndim != 3 or gates.shape != indices.shape:
        raise ValueError('expected query[B,T,D], indices/gates[B,T,K]')
    batch, tokens, d = query.shape
    if indices.shape[:2] != (batch, tokens) or w1.ndim != 4 or w2.ndim != 4:
        raise ValueError('incompatible fast state or routing shape')
    b, experts, width, h = w1.shape
    if (b, width) != (batch, d) or w2.shape != (b, experts, h, d):
        raise ValueError('incompatible fast state dimensions')
    if indices.dtype not in (torch.int32, torch.int64):
        raise ValueError('indices must be integer')
    if any(t.device != query.device for t in (indices, gates, w1, w2)):
        raise ValueError('all routed inputs must share a device')
    rows = torch.arange(batch, device=query.device)[:, None, None]
    a, b2 = w1[rows, indices.long()], w2[rows, indices.long()]
    q = query.to(w1.dtype)
    hval = torch.tanh(torch.einsum('btd,btkdh->btkh', q, a))
    output = torch.einsum('btkh,btkhd->btkd', hval, b2)
    return (output * gates.to(output.dtype).unsqueeze(-1)).sum(dim=2)


class DifferentiableTTT(nn.Module):
    """Attach a functional FP32 TTT residual to selected LingBot MoE layers.

    ``initial_state`` returns independent per-session states with a gradient
    path to trainable initial weights. ``use_state`` binds an immutable snapshot
    for one forward call. The caller owns session identity, timestamp ordering,
    stream synchronization and lifetime of states/saved activations.
    """
    def __init__(self, model, *, layers=tuple(range(0, 36, 4)), batch=1,
                 d=128, h=256, scale=0.1, seed=123, kind='ttt', read_backend='gather'):
        super().__init__()
        blocks = [m for m in model.modules() if type(m).__name__ == 'Qwen2TokenMoeBlock']
        self.layers = tuple(layers)
        if not self.layers or len(set(self.layers)) != len(self.layers):
            raise ValueError('layers must be nonempty and unique')
        if batch < 1 or d < 1 or h < 1 or not math.isfinite(scale):
            raise ValueError('invalid dimensions or scale')
        if any(not isinstance(i, int) or i < 0 or i >= len(blocks) for i in self.layers):
            raise ValueError('invalid selected action MoE layer')
        for i in self.layers:
            block = blocks[i]
            if '_ttt_export_route' not in type(block).forward.__code__.co_consts:
                raise RuntimeError('isolated LingBot MoE requires custom route export')
            if getattr(block, '_ttt_export_route', False):
                raise RuntimeError('MoE block already has a route-export consumer')
        if kind not in ('ttt', 'gdn'):
            raise ValueError('kind must be ttt or gdn')
        if read_backend not in ('gather', 'dense'):
            raise ValueError('read_backend must be gather or dense')
        if kind == 'gdn' and read_backend != 'gather':
            raise ValueError('dense read_backend is implemented only for TTT')
        if kind == 'gdn' and h*h != 2*d*h:
            raise ValueError('GDN comparison requires matching fast-state element counts: h=2*d')
        self.batch, self.d, self.h, self.scale, self.kind = batch, d, h, float(scale), kind
        self.read_backend = read_backend
        self.down, self.up = nn.ParameterDict(), nn.ParameterDict()
        self.initial1, self.initial2 = nn.ParameterDict(), nn.ParameterDict()
        self.gdn_in, self.gdn_out = nn.ParameterDict(), nn.ParameterDict()
        self._hooks, self._flags = [], []
        self._state = None
        self.capture_events, self.events = False, {}
        gen = torch.Generator(device='cpu').manual_seed(seed)
        def rand(*shape):
            return torch.randn(*shape, generator=gen, dtype=torch.float32)
        for i in self.layers:
            block = blocks[i]
            weight = block.gate.weight
            device, width, experts = weight.device, weight.shape[1], block.num_experts
            key = str(i)
            self.down[key] = nn.Parameter((rand(d, width)/math.sqrt(width)).to(device))
            self.up[key] = nn.Parameter((rand(width, d)/math.sqrt(d)).to(device))
            if kind == 'ttt':
                self.initial1[key] = nn.Parameter((0.02*rand(experts, d, h)).to(device))
                self.initial2[key] = nn.Parameter((0.02*rand(experts, h, d)).to(device))
            else:
                self.initial1[key] = nn.Parameter((0.02*rand(experts, h, h)).to(device))
                self.gdn_in[key] = nn.Parameter((rand(h, d)/math.sqrt(d)).to(device))
                self.gdn_out[key] = nn.Parameter((rand(d, h)/math.sqrt(h)).to(device))
            self._flags.append((block, '_ttt_export_route' in block.__dict__,
                                block.__dict__.get('_ttt_export_route')))
            block._ttt_export_route = True
            self._hooks.append(block.register_forward_hook(self._hook(i)))

    def initial_state(self):
        def lane(tensor):
            return tensor.unsqueeze(0).expand(self.batch, -1, -1, -1).clone()
        if self.kind == 'ttt':
            return {i: (lane(self.initial1[str(i)]), lane(self.initial2[str(i)])) for i in self.layers}
        return {i: (lane(self.initial1[str(i)]),) for i in self.layers}

    @contextmanager
    def use_state(self, state):
        if set(state) != set(self.layers):
            raise ValueError('one functional state tuple is required per selected layer')
        previous, self._state = self._state, state
        try:
            yield
        finally:
            self._state = previous

    def _hook(self, layer):
        def hook(block, inputs, output):
            if self._state is None:
                raise RuntimeError('bind fast state with use_state before model forward')
            if not isinstance(output, tuple) or len(output) != 4:
                raise RuntimeError('expected exact exported LingBot MoE route')
            y, logits, indices, gates = output
            x = inputs[0]
            if x.ndim != 3 or x.shape[0] != self.batch:
                raise ValueError('input does not match the bound session batch')
            batch, tokens = x.shape[:2]
            if indices.shape != (batch*tokens, block.top_k) or gates.shape != indices.shape:
                raise ValueError('unexpected exported MoE route shape')
            indices = indices.reshape(batch, tokens, block.top_k)
            gates = gates.reshape(batch, tokens, block.top_k)
            query = F.linear(x.to(self.down[str(layer)].dtype), self.down[str(layer)])
            if self.capture_events:
                if layer in self.events:
                    raise RuntimeError('event replay must invoke each layer exactly once')
                self.events[layer] = (query, indices, gates)
            if self.kind == 'ttt':
                w1, w2 = self._state[layer]
                if self.read_backend == 'gather':
                    read = token_routed_read(query, indices, gates, w1, w2)
                else:
                    from .ttt_e2e_read_candidates import token_routed_read_dense
                    read = token_routed_read_dense(query, indices, gates, w1, w2)
            else:
                from .gdn_e2e_reference import gdn_read
                (state,) = self._state[layer]
                read = gdn_read(query, indices, gates, state, self.gdn_in[str(layer)],
                                self.gdn_out[str(layer)])
            residual = F.linear(read, self.up[str(layer)]).to(y.dtype)
            return y + self.scale*residual, logits
        return hook

    @contextmanager
    def capture_native_events(self):
        """Capture one query/route per layer for a native GDN write.

        A caller must use a dedicated replay with exactly one invocation per
        layer and copy/consume `events` before another forward/reset. No
        feedback or timing relationship is inferred. The captured values are
        graph-connected unless the caller explicitly uses no_grad.
        """
        if self.capture_events:
            raise RuntimeError('nested event capture is not supported')
        self.events.clear()
        self.capture_events = True
        try:
            yield self.events
        finally:
            self.capture_events = False

    def close(self):
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        for block, had_flag, old_value in self._flags:
            if had_flag:
                block._ttt_export_route = old_value
            else:
                del block._ttt_export_route
        self._flags.clear()
        self._state = None
        self.events.clear()


class DifferentiableGDN(DifferentiableTTT):
    """Same-route same-state-size linear reference; writing is separate."""
    def __init__(self, model, **kwargs):
        if 'kind' in kwargs:
            raise TypeError('DifferentiableGDN chooses kind automatically')
        super().__init__(model, kind='gdn', **kwargs)


class PhysicalOutcomeHead(nn.Module):
    """Predict aligned physical feedback from full velocity and executed action."""
    def __init__(self, action_dim, feedback_dim, hidden_dim=128, *, device=None,
                 dtype=torch.float32):
        super().__init__()
        if min(action_dim, feedback_dim, hidden_dim) < 1:
            raise ValueError('head dimensions must be positive')
        self.net = nn.Sequential(nn.Linear(2*action_dim, hidden_dim, device=device, dtype=dtype),
                                 nn.Tanh(),
                                 nn.Linear(hidden_dim, feedback_dim, device=device, dtype=dtype))

    def forward(self, velocity, executed_action):
        if velocity.shape != executed_action.shape or velocity.ndim != 3:
            raise ValueError('velocity and executed actions must have equal [B,T,A] shape')
        dtype = self.net[0].weight.dtype
        return self.net(torch.cat((velocity.to(dtype), executed_action.to(dtype)), dim=-1))


def physical_loss(head, velocity, executed_action, feedback, mask=None):
    """Masked endpoint MSE. Feedback and the logged action are stop-gradient."""
    pred = head(velocity, executed_action.detach())
    if feedback.shape != pred.shape or feedback.device != pred.device:
        raise ValueError('feedback must match predicted [B,T,P] and device')
    if mask is None:
        mask = torch.ones_like(feedback, dtype=torch.bool)
    if mask.shape != feedback.shape or mask.dtype != torch.bool or mask.device != pred.device:
        raise ValueError('mask must be boolean and match feedback')
    if not bool(mask.any()):
        raise ValueError('at least one observed feedback value is required')
    target = torch.where(mask, feedback.detach(), torch.zeros_like(feedback))
    if not bool(torch.isfinite(target).all()):
        raise ValueError('observed feedback must be finite')
    if not bool(torch.isfinite(pred).all()):
        raise ValueError('predicted physical feedback must be finite')
    residual = torch.where(mask, pred-target, torch.zeros_like(pred))
    return 0.5*residual.square().sum()/mask.sum()


def flow_matching_inputs(action_target, noise, time, mask=None):
    """Construct LingBot flow inputs using only supplied valid action labels.

    The target action, noise, flow time and mask are fixed data. At every
    invalid coordinate the input is replaced by constant zero *before* the
    model sees it, so changing an unknown label cannot leak into the model
    through x_tau. This reference makes no assertion that zero is the missing
    value representation used by a trained checkpoint: the caller must ensure
    causal context, attention/masking and train/inference padding semantics
    agree. Sensor outcomes are not action labels; meaningful supervision
    requires an independently verified expert or reliable behavior label.
    """
    if not isinstance(action_target, torch.Tensor) or action_target.ndim != 3:
        raise ValueError('action_target must be [B,T,A]')
    if not isinstance(noise, torch.Tensor) or noise.shape != action_target.shape:
        raise ValueError('noise must match action_target')
    if not isinstance(time, torch.Tensor) or time.shape != action_target.shape[:1]:
        raise ValueError('time must have shape [B]')
    if any(t.device != action_target.device for t in (noise, time)):
        raise ValueError('action, noise and time must share a device')
    if not action_target.is_floating_point() or not noise.is_floating_point() or not time.is_floating_point():
        raise ValueError('action, noise and time must be floating-point')
    if mask is None:
        mask = torch.ones_like(action_target, dtype=torch.bool)
    if mask.shape != action_target.shape or mask.dtype != torch.bool or mask.device != action_target.device:
        raise ValueError('mask must be boolean [B,T,A] on the action device')
    if not bool(mask.any()):
        raise ValueError('at least one valid action label is required')
    target = torch.where(mask, action_target.detach(), torch.zeros_like(action_target))
    eps = noise.detach().to(action_target.dtype)
    tau = time.detach().to(action_target.dtype)
    if not bool(torch.isfinite(target).all()) or not bool(torch.isfinite(eps).all()):
        raise ValueError('valid action labels and noise must be finite')
    if not bool(torch.isfinite(tau).all()) or not bool(((tau >= 0) & (tau <= 1)).all()):
        raise ValueError('time must be finite and in [0,1]')
    tau3 = tau[:, None, None]
    x = torch.where(mask, (1-tau3)*target + tau3*eps, torch.zeros_like(target))
    velocity_target = torch.where(mask, eps-target, torch.zeros_like(target))
    return x, velocity_target, mask


def action_flow_matching_loss(predict_velocity, action_target, noise, time, *,
                              mask=None, weight=None, loss_type='fm'):
    """Complete action-velocity loss with LingBot's flow direction.

    ``predict_velocity(x_tau, time)`` must run the full action network under
    the intended fast-state binding. ``weight[B]`` is an externally supplied,
    detached reliability/success weight; it does not make self-imitation a
    ground-truth expert target or an unbiased policy-gradient method.
    Valid-label loss is averaged within each session, then weighted and
    averaged over sessions with valid labels. The denominator is the number of
    valid sessions, not sum(weight): a reliability weight scales that session's
    update even for B=1, and all-zero weights produce a differentiable no-op.
    """
    if not callable(predict_velocity):
        raise TypeError('predict_velocity must be callable')
    if loss_type not in ('fm', 'L1_fm'):
        raise ValueError('loss_type must be fm or L1_fm')
    x, target, valid = flow_matching_inputs(action_target, noise, time, mask)
    velocity = predict_velocity(x, time.detach())
    if not isinstance(velocity, torch.Tensor) or velocity.shape != target.shape or velocity.device != target.device:
        raise ValueError('model velocity must match action target shape and device')
    if not bool(torch.isfinite(velocity).all()):
        raise ValueError('model velocity must be finite')
    if weight is None:
        weight = torch.ones(action_target.shape[0], device=action_target.device, dtype=velocity.dtype)
    if not isinstance(weight, torch.Tensor) or weight.shape != action_target.shape[:1] or weight.device != target.device:
        raise ValueError('weight must have shape [B] on the action device')
    weight = weight.detach().to(velocity.dtype)
    if not bool(torch.isfinite(weight).all()) or not bool((weight >= 0).all()):
        raise ValueError('weight must be finite and non-negative')
    counts = valid.flatten(1).sum(1)
    active_weights = torch.where(counts > 0, weight, torch.zeros_like(weight))
    residual = velocity-target.to(velocity.dtype)
    point_loss = residual.square() if loss_type == 'fm' else residual.abs()
    masked = torch.where(valid, point_loss, torch.zeros_like(point_loss))
    per_session = masked.flatten(1).sum(1)/counts.clamp_min(1)
    return (per_session*active_weights).sum()/(counts > 0).sum()


def inner_update(loss, state, eta, *, create_graph=True):
    """One functional endpoint-loss gradient step, preserving outer gradients."""
    if loss.ndim != 0:
        raise ValueError('loss must be scalar')
    layers = sorted(state)
    flat = [tensor for layer in layers for tensor in state[layer]]
    if not flat or any(not t.requires_grad for t in flat):
        raise ValueError('fast states must require gradients')
    grads = torch.autograd.grad(loss, flat, create_graph=create_graph)
    new_flat = [p-eta*g for p, g in zip(flat, grads)]
    result, offset = {}, 0
    for layer in layers:
        n = len(state[layer])
        result[layer] = tuple(new_flat[offset:offset+n])
        offset += n
    return result
