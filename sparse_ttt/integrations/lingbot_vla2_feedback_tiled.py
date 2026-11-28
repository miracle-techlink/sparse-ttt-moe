"""Inference-only LingBot sidecar with optional strict TileLang feedback.

This does not alter the original sidecar or its default PyTorch feedback. Each
session/layer owns one state. A feedback event is staged across all layers and
published only after every layer succeeds. The API is not a lock or a GPU
cross-stream transaction: callers serialize reads/writes, preserve sampling
snapshot lifetime, and bind each bank to the correct trajectory. Targets are
explicit latent tensors supplied by the caller; no robot sensor mapping is
invented here. The TileLang candidate computes an FP32 local loss gradient,
not outer training or meta-gradients.
"""
from types import SimpleNamespace
import torch
from .lingbot_vla2 import FastBank, LingBotTTTHandle, physical_feedback


class StagedFeedbackMixin:
    def __init__(self,model,args):
        self.feedback_backend=getattr(args,'feedback_backend','torch')
        if self.feedback_backend not in ('torch','tilelang'):
            raise ValueError('feedback_backend must be torch or tilelang')
        super().__init__(model,args)

    def feedback_event(self,observations,*,lr=0.01,event_id=0):
        """Submit one caller-supplied latent event for each selected layer.

        observations[layer] = (q, indices, gates, target, valid). These tensors
        must describe actual available feedback if used for online adaptation;
        they are detached inputs to an inference-only local update. All layer
        results are staged, then bank references are replaced together only if
        all validation and updates succeed. Callers must provide unique ordered
        event IDs and must not concurrently read/write the handle.
        """
        if not isinstance(observations,dict) or set(observations)!=set(self.layers):
            raise ValueError('feedback event must contain every selected layer exactly once')
        staged={}
        if self.feedback_backend=='tilelang':
            from sparse_ttt.backends.tilelang.token_feedback_candidate import physical_feedback_tilelang
            update=physical_feedback_tilelang
        else:
            update=physical_feedback
        with torch.no_grad():
            for layer in self.layers:
                values=observations[layer]
                if not isinstance(values,(tuple,list)) or len(values)!=5:
                    raise ValueError('layer feedback must be (q, indices, gates, target, valid)')
                bank=self.banks[layer]
                candidate=FastBank(bank.w1,bank.w2,bank.last_event)
                update(candidate,*values,lr=lr,event_id=event_id)
                staged[layer]=candidate
        self.banks.update(staged)

    def feedback_synthetic(self,*,lr=0.01,event_id=0):
        """Benchmark-only synthetic target; never invoked by denoising."""
        source=self.last_observation if self.capture_feedback else self.synthetic_observation
        if set(source)!=set(self.layers):
            raise RuntimeError('prepare fixed synthetic feedback or capture a sampling pass first')
        observations={}
        for layer in self.layers:
            query,indices,gates=source[layer]
            target=query*0.2+0.01
            valid=torch.ones(query.shape[:2],device=query.device,dtype=torch.bool)
            observations[layer]=(query,indices,gates,target,valid)
        self.feedback_event(observations,lr=lr,event_id=event_id)


class LingBotTTTFeedbackHandle(StagedFeedbackMixin,LingBotTTTHandle):
    pass


def attach(model,args=None):
    """Attach sidecar, defaulting to PyTorch feedback and existing read path."""
    return LingBotTTTFeedbackHandle(model,args or SimpleNamespace())
