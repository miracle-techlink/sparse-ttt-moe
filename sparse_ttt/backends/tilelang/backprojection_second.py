"""One further VJP for physical backprojection; CUDA candidate, unverified."""
from functools import lru_cache
import torch


@lru_cache(maxsize=128)
def _build(batch,k,width,sensors,device_index,capability):
    del device_index,capability
    import tilelang
    import tilelang.language as T
    @tilelang.jit(out_idx=[8,9,10,11],target='cuda')
    def build():
        @T.prim_func
        def main(pred:T.Tensor((batch,sensors),T.float32), head:T.Tensor((sensors,width),T.float32),
                 gate:T.Tensor((batch,k),T.float32), tv:T.Tensor((batch,sensors+1),T.float32),
                 up:T.Tensor((batch,k,width),T.float32), vp:T.Tensor((batch,sensors),T.float32),
                 vh:T.Tensor((sensors,width),T.float32), vg:T.Tensor((batch,k),T.float32),
                 op:T.Tensor((batch,sensors),T.float32), oh:T.Tensor((sensors,width),T.float32),
                 og:T.Tensor((batch,k),T.float32), oz:T.Tensor((batch,k,width),T.float32)):
            with T.Kernel(1,threads=32):
                residual=T.alloc_local((sensors,),T.float32)
                t=T.alloc_local((width,),T.float32)
                c=T.alloc_local((width,),T.float32)
                u=T.alloc_local((width,),T.float32)
                a=T.alloc_local((width,),T.float32)
                acc=T.alloc_local((1,),T.float32)
                for _ in T.Parallel(1):
                    for p in T.serial(sensors):
                        for d in T.serial(width): oh[p,d]=0.
                    for b in T.serial(batch):
                        for p in T.serial(sensors):
                            residual[p]=0.
                            op[b,p]=0.
                            if tv[b,sensors]>0.5:
                                residual[p]=(pred[b,p]-tv[b,p])/sensors
                        for d in T.serial(width):
                            t[d]=0.; c[d]=0.; u[d]=0.; a[d]=0.
                            if tv[b,sensors]>0.5:
                                for e in T.serial(k):
                                    t[d]+=up[b,e,d]*gate[b,e]
                                    c[d]+=vg[b,e]*up[b,e,d]
                                for p in T.serial(sensors):
                                    u[d]+=residual[p]*head[p,d]
                                    a[d]+=vp[b,p]*head[p,d]/sensors+vh[p,d]*residual[p]
                        for p in T.serial(sensors):
                            if tv[b,sensors]>0.5:
                                acc[0]=0.
                                for d in T.serial(width):
                                    acc[0]+=(vh[p,d]*t[d]+c[d]*head[p,d])/sensors
                                    oh[p,d]+=vp[b,p]*t[d]/sensors+c[d]*residual[p]
                                op[b,p]=acc[0]
                        for e in T.serial(k):
                            acc[0]=0.
                            for d in T.serial(width):
                                oz[b,e,d]=0.
                                if tv[b,sensors]>0.5:
                                    acc[0]+=up[b,e,d]*a[d]
                                    oz[b,e,d]=gate[b,e]*a[d]+vg[b,e]*u[d]
                            og[b,e]=acc[0]
        return main
    return build()


class BackprojectionVjp(torch.autograd.Function):
    """First VJP as an operator, with one further VJP."""
    @staticmethod
    def forward(ctx,pred,head,gate,target,valid,up,backend):
        ctx.save_for_backward(pred,head,gate,target,valid,up)
        ctx.backend=backend
        if backend=='emulated':
            mask=valid[:,None]
            r=torch.where(mask,pred-torch.where(mask,target,torch.zeros_like(target)),torch.zeros_like(pred)) / pred.shape[1]
            safe_gate=torch.where(mask,gate,torch.zeros_like(gate))
            safe_up=torch.where(mask[...,None],up,torch.zeros_like(up))
            u=r@head
            t=(safe_up*safe_gate[...,None]).sum(1)
            dp=torch.where(mask,t@head.T/pred.shape[1],torch.zeros_like(pred))
            return dp,r.T@t,(safe_up*u[:,None,:]).sum(-1)
        if backend!='tilelang' or pred.device.type!='cuda' or pred.dtype!=torch.float32:
            raise ValueError('backprojection VJP requires CUDA FP32 or CPU emulation')
        from .vjp_kernels import backprojection_vjp
        return tuple(backprojection_vjp(pred,head,gate,target,valid,up))

    @staticmethod
    def backward(ctx,vp,vh,vg):
        pred,head,gate,target,valid,up=ctx.saved_tensors
        if vp is None: vp=torch.zeros_like(pred)
        if vh is None: vh=torch.zeros_like(head)
        if vg is None: vg=torch.zeros_like(gate)
        if ctx.backend=='emulated':
            mask=valid[:,None]
            r=torch.where(mask,pred-torch.where(mask,target,torch.zeros_like(target)),torch.zeros_like(pred))/pred.shape[1]
            safe_gate=torch.where(mask,gate,torch.zeros_like(gate))
            safe_up=torch.where(mask[...,None],up,torch.zeros_like(up))
            safe_vg=torch.where(mask,vg,torch.zeros_like(vg))
            t=(safe_up*safe_gate[...,None]).sum(1)
            c=(safe_up*safe_vg[...,None]).sum(1)
            u=r@head
            a=torch.where(mask,vp,torch.zeros_like(vp))@head/pred.shape[1]+r@vh
            dp=torch.where(mask,(t@vh.T+c@head.T)/pred.shape[1],torch.zeros_like(pred))
            dh=(torch.where(mask,vp,torch.zeros_like(vp))/pred.shape[1]).T@t+r.T@c
            dg=torch.where(mask,(safe_up*a[:,None,:]).sum(-1),torch.zeros_like(gate))
            dz=safe_gate[...,None]*a[:,None,:]+safe_vg[...,None]*u[:,None,:]
            return dp,dh,dg,None,None,dz,None
        if torch.is_grad_enabled():
            raise NotImplementedError('TileLang backprojection third-order VJP is not implemented')
        from .packing_kernel import pack_target_valid
        with torch.cuda.device(pred.device):
            cap=torch.cuda.get_device_capability(pred.device)
            if cap<(8,0): raise RuntimeError('backprojection second VJP requires SM80+')
            idx=pred.device.index if pred.device.index is not None else torch.cuda.current_device()
            tv=pack_target_valid(target,valid,backend='tilelang')
            result=_build(pred.shape[0],gate.shape[1],head.shape[1],pred.shape[1],idx,cap)(
                pred.contiguous(),head.contiguous(),gate.contiguous(),tv,up.contiguous(),
                vp.contiguous(),vh.contiguous(),vg.contiguous())
        return result[0],result[1],result[2],None,None,result[3],None
