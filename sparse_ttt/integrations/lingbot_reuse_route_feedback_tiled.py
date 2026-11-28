"""Compose exact LingBot route reuse with staged inference-only feedback.

Requires custom route export in an isolated LingBot checkout; see lingbot_reuse_route.
Read backend and feedback backend are independent. The latter defaults to
PyTorch; TileLang must be requested explicitly. Callers must serialize all
reads and writes and supply correctly aligned latent feedback observations.
"""
from types import SimpleNamespace
from .lingbot_reuse_route import ReuseRouteHandle
from .lingbot_vla2_feedback_tiled import StagedFeedbackMixin


class ReuseRouteFeedbackHandle(StagedFeedbackMixin,ReuseRouteHandle):
    pass


def attach(model,args=None):
    return ReuseRouteFeedbackHandle(model,args or SimpleNamespace())
