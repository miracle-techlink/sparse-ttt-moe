import tilelang,tvm
from sparse_ttt.backends.tilelang import token_feedback_candidate as module
old=tilelang.jit
def no_jit(*a,**kw):return lambda f:f
try:
 tilelang.jit=no_jit
 for dims in [(2,3,4,2,3,4),(1,51,32,4,128,256)]:
  for name in ('_hidden','_slot','_residual','_gradh','_update'):
   args=(*dims,0,(8,0)) if name=='_update' else ((*dims[:4],'int64',0,(8,0)) if name=='_slot' else (*dims,'int64',0,(8,0)))
   f=getattr(module,name)(*args); print('parsed',dims,name,type(f).__name__,flush=True)
   target=tvm.target.Target({'kind':'cuda','arch':'sm_80'})
   with target:tilelang.lower(f,target=target,enable_device_compile=True)
   print('compiled',dims,name,flush=True)
finally:tilelang.jit=old
