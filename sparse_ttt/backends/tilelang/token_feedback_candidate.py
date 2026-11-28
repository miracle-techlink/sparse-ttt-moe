"""Experimental exact-local-feedback candidate, inference only.

Uses FP32 per-session fast states and FP32 local loss, not the BF16 read's
straight-through derivative.  This matches the prototype physical_feedback
reference's local mathematical rule, including a shared token residual and
per-session mean over valid tokens. It offers no outer/meta gradient.

Functional state outputs are committed only after strict validation and an
explicit CUDA synchronization. A caller must serialize sampling/feedback on
its streams and bind bank identity/session lifetime; see module documentation.
"""
from functools import lru_cache
import math
import torch


@lru_cache(maxsize=64)
def _hidden(B,T,E,K,D,H,idxname,dev,cap):
    del dev,cap
    import tilelang
    import tilelang.language as L
    it={'int32':L.int32,'int64':L.int64}[idxname];block=128
    @tilelang.jit(out_idx=[4],target='cuda')
    def build():
        @L.prim_func
        def main(q:L.Tensor((B,T,D),L.float32),idx:L.Tensor((B,T,K),it),
                 valid:L.Tensor((B,T),L.bool),w:L.Tensor((B,E,D,H),L.float32),
                 out:L.Tensor((B,T,K,H),L.float32)):
            with L.Kernel(B*T*K,(H+block-1)//block,threads=128) as (r,tile):
                b=r//(T*K);t=(r//K)%T;k=r%K;expert=idx[b,t,k]
                acc=L.alloc_local((1,),L.float32)
                for j in L.Parallel(block):
                    h=tile*block+j
                    if h<H:
                        acc[0]=0.
                        if valid[b,t] and expert>=0 and expert<E:
                            for d in L.serial(D):acc[0]+=q[b,t,d]*w[b,expert,d,h]
                        out[b,t,k,h]=L.tanh(acc[0])
        return main
    return build()


@lru_cache(maxsize=64)
def _slot(B,T,E,K,idxname,dev,cap):
    del dev,cap
    import tilelang
    import tilelang.language as L
    it={'int32':L.int32,'int64':L.int64}[idxname];block=128
    @tilelang.jit(out_idx=[2,3],target='cuda')
    def build():
        @L.prim_func
        def main(idx:L.Tensor((B,T,K),it),valid:L.Tensor((B,T),L.bool),
                 slots:L.Tensor((B,E,T),L.int32),count:L.Tensor((B,),L.float32)):
            with L.Kernel(B,E,(T+block-1)//block,threads=128) as (b,e,tile):
                n=L.alloc_local((1,),L.float32);pos=L.alloc_local((1,),L.int32)
                for j in L.Parallel(block):
                    t=tile*block+j
                    if t<T:
                        pos[0]=-1
                        if valid[b,t]:
                            for k in L.serial(K):
                                if idx[b,t,k]==e:pos[0]=k
                        slots[b,e,t]=pos[0]
                    if e==0 and tile==0 and j==0:
                        n[0]=0.
                        for u in L.serial(T):
                            if valid[b,u]:n[0]+=1.
                        count[b]=L.max(n[0],1.)
        return main
    return build()


@lru_cache(maxsize=64)
def _residual(B,T,E,K,D,H,idxname,dev,cap):
    del dev,cap
    import tilelang
    import tilelang.language as L
    it={'int32':L.int32,'int64':L.int64}[idxname];block=128
    @tilelang.jit(out_idx=[6],target='cuda')
    def build():
        @L.prim_func
        def main(hidden:L.Tensor((B,T,K,H),L.float32),idx:L.Tensor((B,T,K),it),
                 gates:L.Tensor((B,T,K),L.float32),w:L.Tensor((B,E,H,D),L.float32),
                 target:L.Tensor((B,T,D),L.float32),valid:L.Tensor((B,T),L.bool),
                 residual:L.Tensor((B,T,D),L.float32)):
            with L.Kernel(B*T,(D+block-1)//block,threads=128) as (row,tile):
                b=row//T;t=row%T;part=L.alloc_local((1,),L.float32);pred=L.alloc_local((1,),L.float32)
                for j in L.Parallel(block):
                    d=tile*block+j
                    if d<D:
                        pred[0]=0.
                        if valid[b,t]:
                            for k in L.serial(K):
                                expert=idx[b,t,k];part[0]=0.
                                if expert>=0 and expert<E:
                                    for h in L.serial(H):part[0]+=hidden[b,t,k,h]*w[b,expert,h,d]
                                pred[0]+=part[0]*gates[b,t,k]
                            residual[b,t,d]=pred[0]-target[b,t,d]
                        else:residual[b,t,d]=0.
        return main
    return build()


@lru_cache(maxsize=64)
def _gradh(B,T,E,K,D,H,idxname,dev,cap):
    del dev,cap
    import tilelang
    import tilelang.language as L
    it={'int32':L.int32,'int64':L.int64}[idxname];block=128
    @tilelang.jit(out_idx=[6],target='cuda')
    def build():
        @L.prim_func
        def main(residual:L.Tensor((B,T,D),L.float32),hidden:L.Tensor((B,T,K,H),L.float32),
                 idx:L.Tensor((B,T,K),it),gates:L.Tensor((B,T,K),L.float32),
                 w:L.Tensor((B,E,H,D),L.float32),valid:L.Tensor((B,T),L.bool),
                 grad:L.Tensor((B,T,K,H),L.float32)):
            with L.Kernel(B*T*K,(H+block-1)//block,threads=128) as (r,tile):
                b=r//(T*K);t=(r//K)%T;k=r%K;expert=idx[b,t,k]
                acc=L.alloc_local((1,),L.float32)
                for j in L.Parallel(block):
                    h=tile*block+j
                    if h<H:
                        acc[0]=0.
                        if valid[b,t] and expert>=0 and expert<E:
                            for d in L.serial(D):acc[0]+=residual[b,t,d]*w[b,expert,h,d]
                            grad[b,t,k,h]=acc[0]*gates[b,t,k]*(1.-hidden[b,t,k,h]*hidden[b,t,k,h])
                        else:grad[b,t,k,h]=0.
        return main
    return build()


@lru_cache(maxsize=64)
def _update(B,T,E,K,D,H,dev,cap):
    del dev,cap
    import tilelang
    import tilelang.language as L
    block=128; n=D*H
    @tilelang.jit(out_idx=[8,9],target='cuda')
    def build():
        @L.prim_func
        def main(q:L.Tensor((B,T,D),L.float32),hidden:L.Tensor((B,T,K,H),L.float32),
                 residual:L.Tensor((B,T,D),L.float32),gradh:L.Tensor((B,T,K,H),L.float32),
                 gates:L.Tensor((B,T,K),L.float32),slot:L.Tensor((B,E,T),L.int32),
                 count:L.Tensor((B,),L.float32),lr:L.Tensor((1,),L.float32),
                 out1:L.Tensor((B,E,D,H),L.float32),out2:L.Tensor((B,E,H,D),L.float32),
                 old1:L.Tensor((B,E,D,H),L.float32),old2:L.Tensor((B,E,H,D),L.float32)):
            with L.Kernel(B,E,(n+block-1)//block,threads=128) as (b,e,tile):
                acc1=L.alloc_local((1,),L.float32);acc2=L.alloc_local((1,),L.float32)
                for j in L.Parallel(block):
                    v=tile*block+j
                    if v<n:
                        d1=v//H;h1=v%H;h2=v//D;d2=v%D
                        acc1[0]=0.;acc2[0]=0.
                        for t in L.serial(T):
                            k=slot[b,e,t]
                            if k>=0:
                                acc1[0]+=q[b,t,d1]*gradh[b,t,k,h1]
                                acc2[0]+=hidden[b,t,k,h2]*residual[b,t,d2]*gates[b,t,k]
                        out1[b,e,d1,h1]=old1[b,e,d1,h1]-lr[0]*(acc1[0]/count[b])
                        out2[b,e,h2,d2]=old2[b,e,h2,d2]-lr[0]*(acc2[0]/count[b])
        return main
    return build()


def physical_feedback_tilelang(bank,q,indices,gates,target,valid,*,lr,event_id):
    """Apply one strict, synchronous, synthetic local feedback event.

    `bank` exposes w1[B,E,D,H], w2[B,E,H,D], last_event. All inputs must be
    CUDA tensors on its device; q/target/gates may be FP32/FP16/BF16, states
    FP32. Hidden and gradients are computed in FP32 to match the reference's
    *separate* FP32 feedback rule, not by differentiating the quantized read.
    Each selected token's shared residual includes all its selected experts;
    per expert we sum in ascending token order and divide by valid-token count
    per session. Distinct experts within one token are required.

    Strict validation and an explicit stream/device synchronization protect
    functional state commit: validation/launch failure leaves bank untouched.
    This is not thread-safe or a cross-stream atomic snapshot; caller serializes
    reads and writes and owns mapping of sessions/physical feedback. Feedback
    targets are supplied explicitly, never synthesized by this function. No
    parameter of the outer model or feedback target is differentiated.
    """
    if not isinstance(event_id,int) or isinstance(event_id,bool) or event_id<=bank.last_event:
        raise ValueError('feedback event must be a new monotonically increasing integer')
    if not isinstance(lr,(int,float)) or isinstance(lr,bool) or not math.isfinite(lr) or lr<0:
        raise ValueError('lr must be a finite non-negative scalar')
    tensors=(q,indices,gates,target,valid,bank.w1,bank.w2)
    if not all(isinstance(x,torch.Tensor) for x in tensors):raise TypeError('tensor inputs required')
    if q.ndim!=3 or target.shape!=q.shape or indices.ndim!=3 or gates.shape!=indices.shape or valid.shape!=q.shape[:2] or valid.dtype!=torch.bool:
        raise ValueError('bad feedback shapes')
    if bank.w1.ndim!=4 or bank.w2.ndim!=4:raise ValueError('state must have rank 4')
    B,T,D=q.shape;Ib,It,K=indices.shape;Bb,E,Wd,H=bank.w1.shape
    if min(B,T,D,K,E,H)<1 or (Ib,It)!=(B,T) or (Bb,Wd)!=(B,D) or bank.w2.shape!=(B,E,H,D) or K>E:
        raise ValueError('incompatible feedback dimensions')
    if q.device.type!='cuda' or any(x.device!=q.device for x in tensors):raise ValueError('all inputs must be on one CUDA device')
    if indices.dtype not in (torch.int32,torch.int64):raise ValueError('routes must be int32/int64')
    if any(x.dtype not in (torch.float32,torch.float16,torch.bfloat16) for x in (q,gates,target)):
        raise ValueError('query/gates/target must be FP16, BF16 or FP32')
    if bank.w1.dtype!=torch.float32 or bank.w2.dtype!=torch.float32:
        raise ValueError('state must be FP32')
    if B*T*K>2147483647 or max(E,(D*H+127)//128,(T+127)//128)>65535:
        raise ValueError('candidate exceeds CUDA launch-grid limits')
    if torch.is_grad_enabled() and any(x.requires_grad for x in (q,gates,target,bank.w1,bank.w2)):
        raise RuntimeError('inference feedback does not support outer gradients')
    with torch.no_grad(),torch.cuda.device(q.device):
        cap=torch.cuda.get_device_capability(q.device)
        if cap<(8,0):raise RuntimeError('requires SM80 or newer')
        v=valid[:,:,None]
        if bool((((indices<0)|(indices>=E))&v).any()):raise ValueError('valid route index out of bounds')
        safe_ids=torch.where(v,indices,torch.zeros_like(indices)).long()
        if K>1:
            sorted_idx=torch.sort(safe_ids,dim=-1).values
            if bool(((sorted_idx[:,:,1:]==sorted_idx[:,:,:-1])&v).any()):raise ValueError('duplicate expert within one token route')
        for val in (q,target,gates):
            if bool((~torch.isfinite(torch.where(v,val,torch.zeros_like(val)))).any()):raise ValueError('valid feedback must be finite')
        # E-sized selected mask: strict safety without materializing [B,T,K,D,H].
        hits=torch.zeros((B,E),device=q.device,dtype=torch.int32)
        hits.scatter_add_(1,safe_ids.reshape(B,T*K),v.expand(B,T,K).reshape(B,T*K).to(torch.int32))
        active=hits>0
        for state in (bank.w1,bank.w2):
            if bool((~torch.isfinite(torch.where(active[:,:,None,None],state,torch.zeros_like(state)))).any()):
                raise ValueError('active selected fast weights must be finite')
        dev=q.device.index if q.device.index is not None else torch.cuda.current_device()
        idx_name=str(indices.dtype).split('.')[-1]
        qf=q.float().contiguous();gf=gates.float().contiguous();yf=target.float().contiguous()
        validc=valid.contiguous();idxc=indices.contiguous();w1=bank.w1.contiguous();w2=bank.w2.contiguous()
        lr_t=torch.tensor([lr],device=q.device,dtype=torch.float32)
        h=_hidden(B,T,E,K,D,H,idx_name,dev,cap)(qf,idxc,validc,w1)
        slots,count=_slot(B,T,E,K,idx_name,dev,cap)(idxc,validc)
        residual=_residual(B,T,E,K,D,H,idx_name,dev,cap)(h,idxc,gf,w2,yf,validc)
        gh=_gradh(B,T,E,K,D,H,idx_name,dev,cap)(residual,h,idxc,gf,w2,validc)
        nw1,nw2=_update(B,T,E,K,D,H,dev,cap)(qf,h,residual,gh,gf,slots,count,lr_t,w1,w2)
        # Complete before exposing any state/event change to callers. The two
        # assignments are not a concurrency protocol; caller owns serialization.
        torch.cuda.synchronize(q.device)
        bank.w1=nw1;bank.w2=nw2;bank.last_event=event_id
