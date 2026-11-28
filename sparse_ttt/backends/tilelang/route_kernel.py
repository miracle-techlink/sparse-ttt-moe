"""Deterministic top-k logits routing with TileLang VJP candidates.

CUDA candidates are uncompiled/untested on A100. Tie order is descending
logit then ascending expert id; CPU/PyTorch topk does not guarantee the same
order on ties. Inputs must be finite. Selection is piecewise differentiable,
not differentiable at ties; index gradients are unsupported. Router projection
is a separate operation in this module.
"""
from functools import lru_cache
import torch


@lru_cache(maxsize=128)
def _build_forward(batch, experts, k, device_index, capability):
    del device_index, capability
    try:
        import tilelang
        import tilelang.language as T
    except ImportError as e:
        raise RuntimeError('TileLang is required for CUDA routing') from e

    @tilelang.jit(out_idx=[1, 2], target='cuda')
    def build():
        @T.prim_func
        def main(logits: T.Tensor((batch, experts), T.float32),
                 ids: T.Tensor((batch, k), T.int64),
                 gates: T.Tensor((batch, k), T.float32)):
            with T.Kernel(batch, threads=32) as b:
                best = T.alloc_local((1,), T.float32)
                best_id = T.alloc_local((1,), T.int64)
                seen = T.alloc_local((1,), T.int32)
                for _ in T.Parallel(1):
                    for j in T.serial(k):
                        best[0] = T.float32(-3.4028234663852886e38)
                        best_id[0] = -1
                        for e in T.serial(experts):
                            seen[0] = 0
                            for s in T.serial(j):
                                if ids[b, s] == e:
                                    seen[0] = 1
                            if seen[0] == 0:
                                if best_id[0] < 0 or logits[b, e] > best[0]:
                                    best[0] = logits[b, e]
                                    best_id[0] = e
                        ids[b, j] = best_id[0]
                        gates[b, j] = 1.0 / (1.0 + T.exp(-best[0]))
        return main
    return build()


@lru_cache(maxsize=128)
def _build_backward(batch, experts, k, device_index, capability):
    del device_index, capability
    try:
        import tilelang
        import tilelang.language as T
    except ImportError as e:
        raise RuntimeError('TileLang is required for CUDA router VJP') from e
    block = 128
    @tilelang.jit(out_idx=[3], target='cuda')
    def build():
        @T.prim_func
        def main(dgate: T.Tensor((batch, k), T.float32),
                 gate: T.Tensor((batch, k), T.float32),
                 ids: T.Tensor((batch, k), T.int64),
                 dlogits: T.Tensor((batch, experts), T.float32)):
            with T.Kernel(batch, (experts + block - 1) // block, threads=128) as (b, tile):
                for i in T.Parallel(block):
                    e = tile * block + i
                    if e < experts:
                        dlogits[b, e] = 0.0
                        for j in T.serial(k):
                            if ids[b, j] == e:
                                dlogits[b, e] = dgate[b, j] * gate[b, j] * (1.0 - gate[b, j])
        return main
    return build()


@lru_cache(maxsize=128)
def _build_route_vjp2(batch, experts, k, device_index, capability):
    del device_index, capability
    import tilelang
    import tilelang.language as T
    block = 128
    @tilelang.jit(out_idx=[4, 5], target='cuda')
    def build():
        @T.prim_func
        def main(ddlogits:T.Tensor((batch,experts),T.float32),
                 dgate:T.Tensor((batch,k),T.float32), gate:T.Tensor((batch,k),T.float32),
                 ids:T.Tensor((batch,k),T.int64),
                 ddgate:T.Tensor((batch,k),T.float32), dgateval:T.Tensor((batch,k),T.float32)):
            with T.Kernel(batch,(k+block-1)//block,threads=128) as (b,tile):
                for i in T.Parallel(block):
                    j=tile*block+i
                    if j<k:
                        v=ddlogits[b,ids[b,j]]
                        g=gate[b,j]
                        ddgate[b,j]=v*g*(1.0-g)
                        dgateval[b,j]=v*dgate[b,j]*(1.0-2.0*g)
        return main
    return build()


def _raw_forward(logits, k, backend):
    if backend == 'emulated':
        ids = torch.argsort(logits, dim=-1, descending=True, stable=True)[:, :k]
        return ids, torch.sigmoid(logits.gather(1, ids))
    with torch.cuda.device(logits.device):
        cap = torch.cuda.get_device_capability(logits.device)
        if cap < (8, 0):
            raise RuntimeError('candidate routing requires SM80 or newer')
        idx = logits.device.index if logits.device.index is not None else torch.cuda.current_device()
        return _build_forward(logits.shape[0], logits.shape[1], k, idx, cap)(logits.contiguous())


class _RouteVjp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dgate, gates, ids, experts, backend):
        ctx.save_for_backward(dgate, gates, ids)
        ctx.backend = backend
        if backend == 'emulated':
            return torch.zeros((gates.shape[0], experts), device=gates.device, dtype=gates.dtype).scatter(
                1, ids, dgate * gates * (1 - gates))
        with torch.cuda.device(gates.device):
            cap = torch.cuda.get_device_capability(gates.device)
            idx = gates.device.index if gates.device.index is not None else torch.cuda.current_device()
            return _build_backward(gates.shape[0], experts, gates.shape[1], idx, cap)(
                dgate.contiguous(), gates.contiguous(), ids.contiguous())

    @staticmethod
    def backward(ctx, ddlogits):
        dgate, gates, ids = ctx.saved_tensors
        if ctx.backend == 'tilelang':
            if torch.is_grad_enabled():
                raise NotImplementedError('TileLang router third-order VJP is not implemented')
            with torch.cuda.device(gates.device):
                cap=torch.cuda.get_device_capability(gates.device)
                idx=gates.device.index if gates.device.index is not None else torch.cuda.current_device()
                a,b=_build_route_vjp2(gates.shape[0],ddlogits.shape[1],gates.shape[1],idx,cap)(
                    ddlogits.contiguous(),dgate.contiguous(),gates.contiguous(),ids.contiguous())
            return a,b,None,None,None
        # CPU emulation only; no silent GPU higher-order fallback.
        v = ddlogits.gather(1, ids)
        return v * gates * (1 - gates), v * dgate * (1 - 2 * gates), None, None, None


class _Route(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, k, backend):
        ids, gates = _raw_forward(logits, k, backend)
        ctx.save_for_backward(ids, gates)
        ctx.experts = logits.shape[1]
        ctx.backend = backend
        ctx.mark_non_differentiable(ids)
        return ids, gates

    @staticmethod
    def backward(ctx, dids, dgates):
        ids, gates = ctx.saved_tensors
        if dgates is None:
            return None, None, None
        return _RouteVjp.apply(dgates, gates, ids, ctx.experts, ctx.backend), None, None


def route_topk(logits, k, *, backend='tilelang'):
    """Route finite logits [B,E] to k unique indices and sigmoid gates.

    Shapes > 0, integer 1 <= k <= E. Inputs in a given session must be finite;
    this contract avoids a GPU->CPU synchronization in production. On ties the
    lowest expert id wins. 'emulated' is CPU-only; no implicit CUDA fallback.
    The TileLang backend requires CUDA FP32, and has not been tested on A100.
    """
    if not isinstance(logits, torch.Tensor) or logits.ndim != 2:
        raise ValueError('logits must have shape [B,E]')
    b, e = logits.shape
    if not isinstance(k, int) or isinstance(k, bool) or not (b > 0 and e > 0 and 1 <= k <= e):
        raise ValueError('positive B,E and integer 1 <= k <= E required')
    if not logits.is_floating_point():
        raise ValueError('logits must be real floating point')
    if backend == 'eager':
        ids = torch.argsort(logits, dim=-1, descending=True, stable=True)[:, :k]
        return ids, torch.sigmoid(logits.gather(1, ids))
    if backend == 'emulated':
        if logits.device.type != 'cpu':
            raise ValueError('emulated routing requires CPU; no fallback')
        return _Route.apply(logits, k, backend)
    if backend != 'tilelang':
        raise ValueError('unknown route backend')
    if logits.device.type != 'cuda' or logits.dtype != torch.float32:
        raise ValueError('TileLang routing requires CUDA FP32 logits')
    return _Route.apply(logits, k, backend)

@lru_cache(maxsize=128)
def _build_linear_forward(batch, width, experts, device_index, capability):
    del device_index, capability
    import tilelang
    import tilelang.language as T
    block=128
    @tilelang.jit(out_idx=[3],target='cuda')
    def build():
        @T.prim_func
        def main(x:T.Tensor((batch,width),T.float32), w:T.Tensor((experts,width),T.float32),
                 bias:T.Tensor((experts,),T.float32), out:T.Tensor((batch,experts),T.float32)):
            with T.Kernel(batch,(experts+block-1)//block,threads=128) as (b,tile):
                acc=T.alloc_fragment((block,),T.float32)
                for i in T.Parallel(block):
                    e=tile*block+i
                    acc[i]=0.
                    if e<experts:
                        acc[i]=bias[e]
                for d in T.serial(width):
                    for i in T.Parallel(block):
                        e=tile*block+i
                        if e<experts:
                            acc[i]+=x[b,d]*w[e,d]
                for i in T.Parallel(block):
                    e=tile*block+i
                    if e<experts:
                        out[b,e]=acc[i]
        return main
    return build()


@lru_cache(maxsize=128)
def _build_linear_backward(batch, width, experts, device_index, capability):
    del device_index, capability
    import tilelang
    import tilelang.language as T
    block=128
    total=max(batch*width,experts*width,experts)
    @tilelang.jit(out_idx=[3,4,5],target='cuda')
    def build():
        @T.prim_func
        def main(dy:T.Tensor((batch,experts),T.float32), x:T.Tensor((batch,width),T.float32),
                 w:T.Tensor((experts,width),T.float32), dx:T.Tensor((batch,width),T.float32),
                 dw:T.Tensor((experts,width),T.float32), db:T.Tensor((experts,),T.float32)):
            with T.Kernel((total+block-1)//block,threads=128) as tile:
                ax=T.alloc_fragment((block,),T.float32)
                aw=T.alloc_fragment((block,),T.float32)
                ab=T.alloc_fragment((block,),T.float32)
                T.clear(ax); T.clear(aw); T.clear(ab)
                for e in T.serial(experts):
                    for i in T.Parallel(block):
                        idx=tile*block+i
                        if idx<batch*width:
                            ax[i]+=dy[idx//width,e]*w[e,idx%width]
                for b in T.serial(batch):
                    for i in T.Parallel(block):
                        idx=tile*block+i
                        if idx<experts*width:
                            aw[i]+=dy[b,idx//width]*x[b,idx%width]
                        if idx<experts:
                            ab[i]+=dy[b,idx]
                for i in T.Parallel(block):
                    idx=tile*block+i
                    if idx<batch*width: dx[idx//width,idx%width]=ax[i]
                    if idx<experts*width: dw[idx//width,idx%width]=aw[i]
                    if idx<experts: db[idx]=ab[i]
        return main
    return build()


@lru_cache(maxsize=128)
def _build_linear_vjp2(batch, width, experts, device_index, capability):
    del device_index, capability
    import tilelang
    import tilelang.language as T
    block=128
    total=max(batch*experts,batch*width,experts*width)
    @tilelang.jit(out_idx=[6,7,8],target='cuda')
    def build():
        @T.prim_func
        def main(dy:T.Tensor((batch,experts),T.float32), x:T.Tensor((batch,width),T.float32),
                 w:T.Tensor((experts,width),T.float32), ddx:T.Tensor((batch,width),T.float32),
                 ddw:T.Tensor((experts,width),T.float32), ddb:T.Tensor((experts,),T.float32),
                 gdy:T.Tensor((batch,experts),T.float32), gx:T.Tensor((batch,width),T.float32),
                 gw:T.Tensor((experts,width),T.float32)):
            with T.Kernel((total+block-1)//block,threads=128) as tile:
                ay=T.alloc_fragment((block,),T.float32)
                ax=T.alloc_fragment((block,),T.float32)
                aw=T.alloc_fragment((block,),T.float32)
                T.clear(ay); T.clear(ax); T.clear(aw)
                for i in T.Parallel(block):
                    j=tile*block+i
                    if j<batch*experts:
                        ay[i]=ddb[j%experts]
                for d in T.serial(width):
                    for i in T.Parallel(block):
                        j=tile*block+i
                        if j<batch*experts:
                            b=j//experts
                            e=j%experts
                            ay[i]+=ddx[b,d]*w[e,d]+x[b,d]*ddw[e,d]
                for e in T.serial(experts):
                    for i in T.Parallel(block):
                        j=tile*block+i
                        if j<batch*width:
                            ax[i]+=dy[j//width,e]*ddw[e,j%width]
                for b in T.serial(batch):
                    for i in T.Parallel(block):
                        j=tile*block+i
                        if j<experts*width:
                            aw[i]+=dy[b,j//width]*ddx[b,j%width]
                for i in T.Parallel(block):
                    j=tile*block+i
                    if j<batch*experts: gdy[j//experts,j%experts]=ay[i]
                    if j<batch*width: gx[j//width,j%width]=ax[i]
                    if j<experts*width: gw[j//width,j%width]=aw[i]
        return main
    return build()


class _LinearVjp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dy, x, w, backend):
        ctx.save_for_backward(dy,x,w)
        ctx.backend=backend
        if backend=='emulated':
            return dy @ w, dy.T @ x, dy.sum(0)
        with torch.cuda.device(x.device):
            cap=torch.cuda.get_device_capability(x.device)
            idx=x.device.index if x.device.index is not None else torch.cuda.current_device()
            return tuple(_build_linear_backward(x.shape[0],x.shape[1],w.shape[0],idx,cap)(
                dy.contiguous(),x.contiguous(),w.contiguous()))

    @staticmethod
    def backward(ctx, ddx, ddw, ddb):
        dy,x,w=ctx.saved_tensors
        if ddx is None: ddx=torch.zeros_like(x)
        if ddw is None: ddw=torch.zeros_like(w)
        if ddb is None: ddb=torch.zeros_like(w[:,0])
        if ctx.backend=='tilelang':
            if torch.is_grad_enabled():
                raise NotImplementedError('TileLang router linear third-order VJP is not implemented')
            with torch.cuda.device(x.device):
                cap=torch.cuda.get_device_capability(x.device)
                idx=x.device.index if x.device.index is not None else torch.cuda.current_device()
                gdy,gx,gw=_build_linear_vjp2(x.shape[0],x.shape[1],w.shape[0],idx,cap)(
                    dy.contiguous(),x.contiguous(),w.contiguous(),ddx.contiguous(),ddw.contiguous(),ddb.contiguous())
            return gdy,gx,gw,None
        return ddx @ w.T + x @ ddw.T + ddb, dy @ ddw, dy.T @ ddx, None


class _RouterLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, bias, backend):
        ctx.save_for_backward(x,w)
        ctx.backend=backend
        if backend=='emulated': return torch.nn.functional.linear(x,w,bias)
        with torch.cuda.device(x.device):
            cap=torch.cuda.get_device_capability(x.device)
            if cap < (8,0): raise RuntimeError('candidate router projection requires SM80 or newer')
            idx=x.device.index if x.device.index is not None else torch.cuda.current_device()
            return _build_linear_forward(x.shape[0],x.shape[1],w.shape[0],idx,cap)(
                x.contiguous(),w.contiguous(),bias.contiguous())

    @staticmethod
    def backward(ctx, dy):
        x,w=ctx.saved_tensors
        dx,dw,db=_LinearVjp.apply(dy,x,w,ctx.backend)
        return dx,dw,db,None


def router_linear(x, weight, bias, *, backend='tilelang'):
    """FP32 context-to-logit projection; FP32 CUDA forward and VJP candidates.

    Input [B,D], weight [E,D], bias [E]. CUDA uses serial reduction and FP32;
    accumulation order can differ from PyTorch F.linear, changing near-tie
    routing. Include this full projection when profiling; GPU unverified.
    """
    if x.ndim!=2 or weight.ndim!=2 or bias.ndim!=1:
        raise ValueError('expected x[B,D], weight[E,D], bias[E]')
    if min(*x.shape,*weight.shape)<1 or x.shape[1]!=weight.shape[1] or bias.shape[0]!=weight.shape[0]:
        raise ValueError('invalid router linear dimensions')
    if not x.is_floating_point() or any(z.device!=x.device or z.dtype!=x.dtype for z in (weight,bias)):
        raise ValueError('router tensors must share real dtype/device')
    if backend=='eager': return torch.nn.functional.linear(x,weight,bias)
    if backend=='emulated':
        if x.device.type!='cpu': raise ValueError('emulated requires CPU')
        return _RouterLinear.apply(x,weight,bias,backend)
    if backend!='tilelang': raise ValueError('unknown backend')
    if x.device.type!='cuda' or x.dtype!=torch.float32:
        raise ValueError('TileLang router linear requires CUDA FP32')
    return _RouterLinear.apply(x,weight,bias,backend)
