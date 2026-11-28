"""Experimental *inference-only* token-routed sidecar for LingBot-VLA2.

One fast-state bank is owned by each (session, selected layer); the token axis
never becomes a session axis.  A hook reads the original MoE's router logits,
reconstructs the same top-k selection and weights, then adds an untrained fast
expert residual.  The route selection is recomputed: this prototype does not
claim a fused or free reuse of LingBot dispatch.  Sampling only reads a frozen
state.  ``physical_feedback`` is an explicit separate operation and is never
called by the denoising hook. It is a synthetic latent-space feedback rule,
not a pretrained robot physical model.  No training support is claimed.
"""
from dataclasses import dataclass
import math
from types import SimpleNamespace
import torch
import torch.nn.functional as F


@dataclass
class FastBank:
    w1: torch.Tensor  # [B,E,D,H], FP32 master
    w2: torch.Tensor  # [B,E,H,D], FP32 master
    last_event: int = -1


def _route(block, logits, batch, tokens):
    """Reconstruct the public V2 per-token router, including correction bias."""
    if logits.shape != (batch*tokens,block.num_experts):
        raise ValueError('LingBot router logits must be [B*T,E]')
    scores=logits.sigmoid() if block._router_activation=='sigmoid' else F.softmax(logits,dim=-1,dtype=torch.float32)
    chosen=torch.topk(scores+block.e_score_correction_bias.unsqueeze(0),block.top_k,dim=-1).indices
    gates=scores.gather(1,chosen)
    if block.norm_topk_prob:
        gates=gates/(gates.sum(dim=-1,keepdim=True)+1e-20)
    if block.routed_scaling_factor!=1.0:
        gates=gates*block.routed_scaling_factor
    return chosen.reshape(batch,tokens,block.top_k), gates.reshape(batch,tokens,block.top_k)


def _gather(bank, indices):
    batch,tokens,k=indices.shape
    rows=torch.arange(batch,device=indices.device)[:,None,None].expand(batch,tokens,k)
    return bank.w1[rows,indices],bank.w2[rows,indices]


def token_read(q,indices,gates,bank,*,backend='tilelang'):
    """[B,T,D] query and [B,T,K] route -> [B,T,D] residual.

    Callers ensure indices are valid.  Route is selected by LingBot's top-k;
    this function deliberately does not synchronize the host to revalidate it.
    For backend='tilelang_direct', external routes use an async GPU bounds
    assertion; tilelang/torch paths materialize the selected state.
    """
    if q.ndim!=3 or indices.ndim!=3 or gates.shape!=indices.shape:
        raise ValueError('expected q[B,T,D], indices/gates[B,T,K]')
    batch,tokens,d=q.shape
    if indices.shape[:2]!=(batch,tokens) or bank.w1.shape[0]!=batch or bank.w1.shape[2]!=d:
        raise ValueError('batch, token or fast-state width mismatch')
    if backend=='tilelang_custom':
        from sparse_ttt.backends.tilelang.token_routed_op import token_routed_read_op
        return token_routed_read_op(q,indices,gates,bank.w1,bank.w2)
    if backend=='tilelang_direct':
        # Public entry point may receive arbitrary external routes, so retain
        # the kernel's safe async bounds validation. This branch must run
        # before any per-token state gather/materialization.
        from sparse_ttt.backends.tilelang.token_routed_read import token_routed_read
        return token_routed_read(q,indices,gates,bank.w1,bank.w2,trusted_route=False)
    k=indices.shape[-1]; h=bank.w1.shape[-1]
    a,b=_gather(bank,indices)
    n=batch*tokens*k
    qr=q[:,:,None,:].expand(-1,-1,k,-1).reshape(n,1,d).to(torch.bfloat16)
    ar=a.reshape(n,d,h).to(torch.bfloat16)
    br=b.reshape(n,h,d).to(torch.bfloat16)
    if backend=='tilelang':
        from sparse_ttt.backends.tilelang.matmul_kernel import tilelang_bmm
        hidden=torch.tanh(tilelang_bmm(qr.contiguous(),ar.contiguous()).float()).to(torch.bfloat16)
        y=tilelang_bmm(hidden.contiguous(),br.contiguous()).float()
    elif backend=='torch':
        hidden=torch.tanh(torch.bmm(qr,ar).float()).to(torch.bfloat16)
        y=torch.bmm(hidden,br).float()
    else:
        raise ValueError('backend must be tilelang, tilelang_direct, tilelang_custom or torch')
    return (y.reshape(batch,tokens,k,d)*gates.float().unsqueeze(-1)).sum(dim=2)


def physical_feedback(bank,q,indices,gates,target,valid,*,lr,event_id):
    """Apply one synthetic supervised feedback event, summing shared experts.

    Objective per session is mean_t 0.5*||sum_k g_tk f_W(q_t)-target_t||²
    over valid tokens. Only selected (session,expert) states are modified.
    Feedback targets are latent vectors supplied by the caller, and are NOT
    inferred from denoising steps. The caller owns transition identity and must
    supply chronological event IDs; repeated/older IDs are rejected. All lanes
    belong to this bank and an all-invalid event is still consumed. This is an
    explicitly synchronous safety-check/reference path, not a fused kernel.
    """
    if not isinstance(event_id,int) or event_id<=bank.last_event:
        raise ValueError('feedback event must be a new monotonically increasing integer')
    if not isinstance(lr,(int,float)) or not math.isfinite(lr) or lr<0:
        raise ValueError('lr must be a finite non-negative scalar')
    if q.ndim!=3 or target.shape!=q.shape or indices.ndim!=3 or gates.shape!=indices.shape or valid.shape!=q.shape[:2] or valid.dtype!=torch.bool:
        raise ValueError('bad feedback shapes')
    batch,tokens,d=q.shape
    if batch!=bank.w1.shape[0] or d!=bank.w1.shape[2] or indices.shape[:2]!=(batch,tokens):
        raise ValueError('feedback does not match bank')
    tensors=(q,indices,gates,target,valid,bank.w1,bank.w2)
    if any(x.device!=bank.w1.device for x in tensors) or indices.dtype not in (torch.int32,torch.int64):
        raise ValueError('feedback device or route dtype mismatch')
    v=valid[:,:,None]
    if bool((((indices<0)|(indices>=bank.w1.shape[1])) & v).any()):
        raise ValueError('valid route index out of bounds')
    k=indices.shape[2]
    if k<1 or k>bank.w1.shape[1]:
        raise ValueError('invalid top-k')
    if k>1:
        vals=torch.sort(torch.where(v,indices,torch.zeros_like(indices)),dim=-1).values
        if bool(((vals[:,:,1:]==vals[:,:,:-1]) & v).any()):
            raise ValueError('duplicate expert within one token route')
    if any(bool((~torch.isfinite(torch.where(valid.unsqueeze(-1),x,torch.zeros_like(x)))).any()) for x in (q,target,gates)):
        raise ValueError('valid feedback must be finite')
    # Explicit no-grad analytic update: one shared residual per token and a
    # mean over valid tokens in each session; repeated experts are index-added.
    with torch.no_grad():
        ids=torch.where(v,indices,torch.zeros_like(indices)).long()
        x=torch.where(v,q,torch.zeros_like(q)).float()
        y=torch.where(v,target,torch.zeros_like(target)).float()
        g=torch.where(v,gates,torch.zeros_like(gates)).float()
        a,b=_gather(bank,ids)
        active=valid[:,:,None,None,None]
        a=torch.where(active,a,torch.zeros_like(a)); b=torch.where(active,b,torch.zeros_like(b))
        if not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(b).all()):
            raise ValueError('active selected fast weights must be finite')
        h=torch.tanh(torch.einsum('btd,btkdh->btkh',x,a))
        pred=torch.einsum('btkh,btkhd->btkd',h,b)
        residual=(pred*g.unsqueeze(-1)).sum(2)-y
        count=valid.sum(dim=1).clamp(min=1).float()
        delta=residual[:,:,None,:]*g[:,:,:,None]/count[:,None,None,None]
        grad2=h.unsqueeze(-1)*delta.unsqueeze(-2)
        grad_h=torch.einsum('btkd,btkhd->btkh',delta,b)*(1-h.square())
        grad1=x[:,:,None,:,None]*grad_h[:,:,:,None,:]
        experts=bank.w1.shape[1]; hidden=bank.w1.shape[-1]
        rows=torch.arange(batch,device=ids.device)[:,None,None]
        flat=(rows*experts+ids).reshape(-1)
        all1=torch.zeros_like(bank.w1).reshape(batch*experts,d,hidden)
        all2=torch.zeros_like(bank.w2).reshape(batch*experts,hidden,d)
        all1.index_add_(0,flat,grad1.reshape(-1,d,hidden))
        all2.index_add_(0,flat,grad2.reshape(-1,hidden,d))
        # Inactive experts remain unchanged. New tensors avoid modifying a bank
        # held by an in-flight sampler; callers must synchronize streams.
        bank.w1=bank.w1-lr*all1.reshape_as(bank.w1)
        bank.w2=bank.w2-lr*all2.reshape_as(bank.w2)
        bank.last_event=event_id


class LingBotTTTHandle:
    def __init__(self,model,args):
        self.model=model
        self.layers=tuple(getattr(args,'layers',list(range(0,36,4))))
        self.d=int(getattr(args,'d',128)); self.h=int(getattr(args,'h',256))
        self.batch=int(getattr(args,'batch',1)); self.scale=float(getattr(args,'scale',0.1))
        self.seed=int(getattr(args,'seed',123)); self.backend=getattr(args,'backend','tilelang')
        self.capture_feedback=bool(getattr(args,'capture_feedback',False)); self.track_reads=bool(getattr(args,'track_reads',False)); self.last_observation={}; self.synthetic_observation={}
        if self.d<1 or self.h<1 or self.batch<1 or not math.isfinite(self.scale):
            raise ValueError('invalid TTT dimensions or scale')
        blocks=[m for m in model.modules() if type(m).__name__=='Qwen2TokenMoeBlock']
        if len(blocks)!=36 or any(not isinstance(i,int) or i<0 or i>=len(blocks) for i in self.layers) or len(set(self.layers))!=len(self.layers):
            raise ValueError('expected 36 action MoE blocks and unique layer indices')
        self.handles=[]; self.banks={}; self.initial={}; self.proj={}; self.read_calls={i:0 for i in self.layers}
        generator=torch.Generator(device='cpu').manual_seed(self.seed)
        for layer in self.layers:
            block=blocks[layer]
            weight=block.gate.weight; device=weight.device; width=weight.shape[1]
            def rand(*shape): return torch.randn(*shape,generator=generator,dtype=torch.float32)
            down=(rand(self.d,width)/math.sqrt(width)).to(device=device,dtype=weight.dtype)
            up=(rand(width,self.d)/math.sqrt(self.d)).to(device=device,dtype=weight.dtype)
            w1=(rand(self.batch,block.num_experts,self.d,self.h)*0.02).to(device)
            w2=(rand(self.batch,block.num_experts,self.h,self.d)*0.02).to(device)
            self.initial[layer]=(w1,w2); self.banks[layer]=FastBank(w1.clone(),w2.clone())
            self.proj[layer]=(down,up)
            self.handles.append(block.register_forward_hook(self._hook(layer)))

    def _hook(self,layer):
        def fn(block,inputs,output):
            if self.scale==0:
                return output
            x=inputs[0]
            if x.ndim!=3 or x.shape[0]!=self.batch:
                raise ValueError('TTT handle is bound to fixed session batch; reset/recreate for new batch')
            if not isinstance(output,tuple) or len(output)!=2:
                raise ValueError('expected LingBot MoE output and router logits')
            y,logits=output
            indices,gates=_route(block,logits,x.shape[0],x.shape[1])
            # Match LingBot: router weights are rounded to hidden dtype.
            gates=gates.to(x.dtype)
            down,up=self.proj[layer]
            if down.dtype != x.dtype:
                # First-use compatibility; leave fixed for subsequent sampling.
                down,up=down.to(x.dtype),up.to(x.dtype)
                self.proj[layer]=(down,up)
            query=F.linear(x,down)
            if self.backend=='tilelang_direct':
                # `indices` is a private same-stream top-k over this block's
                # logits; verify the bank owns exactly the same expert domain.
                # No external routes may use this trusted path. Do not gather
                # per-token weights: kernels directly index the session bank.
                bank=self.banks[layer]
                if bank.w1.shape[1]!=block.num_experts or bank.w2.shape[1]!=block.num_experts:
                    raise ValueError('fast-state expert domain differs from the router')
                from sparse_ttt.backends.tilelang.token_routed_read import token_routed_read
                read=token_routed_read(query,indices,gates,bank.w1,bank.w2,trusted_route=True)
            else:
                read=token_read(query,indices,gates,self.banks[layer],backend=self.backend)
            if self.capture_feedback:
                # Only the most recent query/route is kept for externally
                # supplied feedback; this never updates state during sampling.
                self.last_observation[layer]=(query.detach().float(),indices.detach(),gates.detach())
            residual=F.linear(read.to(up.dtype),up).to(y.dtype)
            if self.track_reads:
                self.read_calls[layer]+=1
            return y+self.scale*residual,logits
        return fn

    def prepare_synthetic_feedback(self,*,tokens=51,seed=321):
        """Prepare fixed synthetic latent feedback outside the timed region.

        Useful for a reproducible write+sampling overhead test without
        collecting model-dependent queries inside a compiled forward. This
        is not sensor feedback or a physical robot interaction.
        """
        if tokens<1:
            raise ValueError('tokens must be positive')
        generator=torch.Generator(device='cpu').manual_seed(seed)
        for layer in self.layers:
            bank=self.banks[layer]; b,e,d=bank.w1.shape[:3]
            block=[m for m in self.model.modules() if type(m).__name__=='Qwen2TokenMoeBlock'][layer]
            k=block.top_k;device=bank.w1.device
            q=(torch.randn(b,tokens,d,generator=generator)*.1).to(device)
            logits=torch.rand(b,tokens,e,generator=generator)
            idx=logits.topk(k,dim=-1).indices.to(device)
            gates=torch.rand(b,tokens,k,generator=generator).to(device)
            self.synthetic_observation[layer]=(q,idx,gates)

    def feedback_synthetic(self,*,lr=0.01,event_id=0):
        """Apply one explicit synthetic feedback event outside sampling.

        This is a benchmark-only target, not robot sensor feedback. Call after
        a completed sampling pass with capture_feedback=True. The safety and
        update kernels are currently PyTorch, not fused TileLang.
        """
        source=self.last_observation if self.capture_feedback else self.synthetic_observation
        if set(source)!=set(self.layers):
            raise RuntimeError('prepare fixed synthetic feedback or capture a sampling pass first')
        staged={}
        for layer in self.layers:
            query,indices,gates=source[layer]
            target=query*0.2+0.01
            valid=torch.ones(query.shape[:2],device=query.device,dtype=torch.bool)
            bank=self.banks[layer]
            candidate=FastBank(bank.w1,bank.w2,bank.last_event)
            physical_feedback(candidate,query,indices,gates,target,valid,lr=lr,event_id=event_id)
            staged[layer]=candidate
        # Commit all layers only after every layer's validation succeeds.
        self.banks.update(staged)

    def reset(self):
        for layer,(w1,w2) in self.initial.items():
            self.banks[layer]=FastBank(w1.clone(),w2.clone())
            self.read_calls[layer]=0
        self.last_observation.clear()
        self.synthetic_observation.clear()

    def close(self):
        for handle in self.handles: handle.remove()
        self.handles.clear()


def attach(model,args=None):
    """Attach frozen inference-only TTT residuals; return resettable handle."""
    return LingBotTTTHandle(model,args or SimpleNamespace())
