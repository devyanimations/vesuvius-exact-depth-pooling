"""Exercise the reviewed helper without requiring the native reader.
The actual implementation is loaded from the candidate AST, not rewritten."""
import ast,hashlib,numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=ROOT/'technical/candidate_prepare.py'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='a854177457933e48eece687c0407fda6006154e9dc8ab1746e045520d8dacfb0'
tree=ast.parse(p.read_text())
fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_mean4_uint8')
ctx={'np':np,'INPUT_Z':84};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(p),'exec'),ctx)
pool=ctx['_mean4_uint8']
def original(v):
 return np.rint(v.astype(np.float32).reshape(21,4,*v.shape[1:]).mean(1)).astype(np.uint8)
s=np.arange(1021,dtype=np.int16);parts=np.stack([np.clip(s-255*j,0,255).astype('u1') for j in range(4)])
v=np.tile(parts[:,None,:],(21,1,1));assert np.array_equal(pool(v),original(v))
rng=np.random.default_rng(21213)
for i in range(100):
 v=rng.integers(0,256,size=(84,1+i%11,2+i%17),dtype='u1')
 v=v[:,::-1,:] if i%2 else v[:,:,::-1]
 assert np.array_equal(pool(v),original(v))
for v in [np.zeros((83,2,2),np.uint8),np.zeros((84,2,2),np.float32),np.zeros((84,2),np.uint8)]:
 try:pool(v)
 except ValueError:pass
 else:raise AssertionError("invalid input accepted")
print("All 1,021 sums, 100 strided cases and 3 invalid inputs passed.")
