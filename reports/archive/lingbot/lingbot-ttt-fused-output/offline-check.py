import tilelang, tvm
from sparse_ttt.backends.tilelang import token_routed_read_fused as module
old=tilelang.jit
def no_jit(*a,**kw):
    return lambda f:f
try:
    tilelang.jit=no_jit
    for shape in [(2,5,4,2,7,11,'int64','float32',0,(8,0)),(1,51,32,4,128,256,'int64','bfloat16',0,(8,0))]:
        f=module._build_output_merge(*shape)
        print('parsed',shape,type(f).__name__,flush=True)
        target=tvm.target.Target({'kind':'cuda','arch':'sm_80'})
        with target:
            tilelang.lower(f,target=target,enable_device_compile=True)
        print('cuda compiled',shape,flush=True)
finally:
    tilelang.jit=old
