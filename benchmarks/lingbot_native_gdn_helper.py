"""Event-to-native-GDN glue for an isolated LingBot inference experiment.

This helper never loads a model or dataset.  The caller replays the actual
pre-action context and executed action while capturing query/route from every
selected layer, and provides the measured, aligned per-action feedback and
mask.  Each layer has an independent, reproducibly random *untrained* physical
event encoder; these new slow parameters and the exact sensor data must be
reported in comparisons.  Nothing here claims physical model quality.

The local physical-target mapping, sample/time alignment, session identity,
versioned snapshots, sensor units, data permissions and cross-stream / robot
I/O are the caller's responsibility.  The encoder strictly checks active
event inputs; the staged write checks the resulting banks before commit.
"""
from time import perf_counter

import torch
from torch import nn

from sparse_ttt.integrations.gdn_e2e_reference import NativeGDNEventProjector


def align_action_feedback(feedback, feedback_mask, *, query_tokens, action_offset,
                          action_valid=None):
    """Explicitly pad action-timestep labels to a captured query sequence.

    `action_offset` must be verified against the action-expert layout; it is
    deliberately not inferred. Tokens with no corresponding real measurement
    have false masks and cannot write. No feedback is broadcast or synthesized.
    Returns (aligned_feedback[B,T,P], aligned_mask[B,T,P], valid[B,T]).
    """
    if feedback.ndim != 3 or feedback_mask.shape != feedback.shape or feedback_mask.dtype != torch.bool:
        raise ValueError('feedback and bool mask must be [B,action_tokens,P]')
    b,n,p=feedback.shape
    if not isinstance(action_offset,int) or action_offset < 0 or action_offset+n > query_tokens:
        raise ValueError('explicit action_offset exceeds captured query tokens')
    if action_valid is None:
        action_valid=torch.ones((b,n),dtype=torch.bool,device=feedback.device)
    if action_valid.shape != (b,n) or action_valid.dtype != torch.bool:
        raise ValueError('action_valid must be bool[B,action_tokens]')
    if feedback_mask.device != feedback.device or action_valid.device != feedback.device:
        raise ValueError('feedback/mask/valid must share a device')
    end=query_tokens-action_offset-n
    def cat_pad(tensor,left,right,fill):
        before=torch.full((b,left,*tensor.shape[2:]),fill,dtype=tensor.dtype,device=tensor.device)
        after=torch.full((b,right,*tensor.shape[2:]),fill,dtype=tensor.dtype,device=tensor.device)
        return torch.cat((before,tensor,after),dim=1)
    return (cat_pad(feedback,action_offset,end,0),
            cat_pad(feedback_mask,action_offset,end,False),
            cat_pad(action_valid,action_offset,end,False))


class NativeGDNWriter(nn.Module):
    """Per-layer native-delta feedback projectors and serial event identity.

    `state` is `{layer: (S[B,E,H,H],)}` and captured `events` is
    `{layer: (q[B,T,D],indices[B,T,K],gates[B,T,K])}`. The state itself is not
    mutated: each event is staged for every layer and published only when all
    layers succeeded. Updates are single-process and not thread/cross-stream
    atomic; the caller serializes event replay, sampling and session ownership.
    """
    def __init__(self, layers, *, d, h, experts, feedback_dim, device,
                 seed=20261128, dtype=torch.float32):
        super().__init__()
        self.layers=tuple(layers)
        if not self.layers or len(set(self.layers)) != len(self.layers):
            raise ValueError('layers must be nonempty and unique')
        self.seed=int(seed); self.feedback_dim=int(feedback_dim); self.last_event=-1
        self.projectors=nn.ModuleDict()
        # Construct on CPU under a forked RNG to avoid affecting action noise;
        # each selected layer has its own deterministic independent parameters.
        with torch.random.fork_rng(devices=[]):
            for layer in self.layers:
                # torch.manual_seed also resets CUDA RNGs, which would change
                # the paired rollout noise. Seed only the forked CPU generator.
                torch.random.default_generator.manual_seed(self.seed + int(layer))
                projector=NativeGDNEventProjector(d,feedback_dim,h,experts,dtype=dtype)
                self.projectors[str(layer)]=projector.to(device)

    @property
    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def reset_sequence(self):
        """Caller also resets/creates the actual per-session fast-state banks."""
        self.last_event=-1

    def write(self, state, events, feedback, feedback_mask, *, event_id,
              action_offset, action_valid=None):
        if not isinstance(event_id,int) or isinstance(event_id,bool) or event_id<=self.last_event:
            raise ValueError('event_id must increase monotonically in the bound session')
        if set(state) != set(self.layers) or set(events) != set(self.layers):
            raise ValueError('state and captured events must cover exactly the selected layers')
        first=events[self.layers[0]]
        if not isinstance(first,(tuple,list)) or len(first)!=3 or first[0].ndim!=3:
            raise ValueError('events must contain captured [B,T,D] queries')
        if feedback.device != first[0].device:
            raise ValueError('feedback and captured events must share a device')
        query_tokens=first[0].shape[1]
        aligned,mask,valid=align_action_feedback(feedback,feedback_mask,
            query_tokens=query_tokens,action_offset=action_offset,action_valid=action_valid)
        # Skip timesteps with no observed feedback in any session, preserving
        # order. Packing cost and nonzero's possible device sync remain inside
        # the timed write. A merely masked token must not incur an 8MiB bank
        # scatter; partial batches are still masked in each selected timestep.
        active=valid & mask.any(dim=-1)
        token_idx=active.any(dim=0).nonzero(as_tuple=True)[0]
        if token_idx.numel()==0:
            raise ValueError('event contains no observed physical feedback')
        aligned=aligned.index_select(1,token_idx)
        mask=mask.index_select(1,token_idx)
        valid=valid.index_select(1,token_idx)
        staged={}
        for layer in self.layers:
            entry=state[layer]; event=events[layer]
            if not isinstance(entry,(tuple,list)) or len(entry)!=1 or not isinstance(event,(tuple,list)) or len(event)!=3:
                raise ValueError('state/event entries must have GDN and captured-query shapes')
            bank,=entry
            query,indices,gates=event
            if query.ndim!=3 or query.shape[1]!=query_tokens:
                raise ValueError('all captured layers must share event token alignment')
            query=query.index_select(1,token_idx)
            indices=indices.index_select(1,token_idx)
            gates=gates.index_select(1,token_idx)
            updated=self.projectors[str(layer)].write(bank,query,aligned,mask,indices,gates,valid)
            staged[layer]=(updated,)
        # Synchronizes the device: deliberately included in timing as part of
        # the strict staged update, not hidden behind asynchronous semantics.
        if not bool(torch.stack([torch.isfinite(staged[i][0]).all() for i in self.layers]).all()):
            raise ValueError('native GDN event produced non-finite fast state')
        self.last_event=event_id
        return staged

    def timed_write(self, state, events, feedback, feedback_mask, *, event_id,
                    action_offset, action_valid=None):
        """Synchronized wall time for this write only, not model replay."""
        first=state[self.layers[0]][0]
        if first.device.type=='cuda': torch.cuda.synchronize(first.device)
        start=perf_counter()
        result=self.write(state,events,feedback,feedback_mask,event_id=event_id,
                          action_offset=action_offset,action_valid=action_valid)
        if first.device.type=='cuda': torch.cuda.synchronize(first.device)
        return result,(perf_counter()-start)*1000
