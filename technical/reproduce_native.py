"""Offline reproducibility for the reviewed Vesuvius patch. Install the frozen
Villa Python environment and native vc_reader first. Input public CT capture
objects must match the manifest; no network or publishing is performed here."""
from pathlib import Path
import argparse,json,hashlib,sys,types,importlib.util,time,statistics
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
def sha(a):return hashlib.sha256(a).hexdigest()
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);sys.modules[name]=m;s.loader.exec_module(m);return m
def main():
 p=argparse.ArgumentParser();p.add_argument('--villa-root',type=Path,required=True);p.add_argument('--object-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=1);p.add_argument('--repeats',type=int,default=5);a=p.parse_args()
 out=a.output.resolve();out.mkdir(parents=True,exist_ok=False);repo=a.villa_root.resolve()/'vesuvius/src/vesuvius'
 for n,q in [('vesuvius',repo),('vesuvius.ink_detection',repo/'ink_detection'),('vesuvius.ink_detection.preprocessing',repo/'ink_detection/preprocessing'),('vesuvius.utils',repo/'utils')]:
  m=types.ModuleType(n);m.__path__=[str(q)];sys.modules[n]=m
 from vc_reader.reader import open_node
 import vc_reader._reader
 orig=repo/'ink_detection/preprocessing/prepare_9um_isotropic_input.py';candidate=ROOT/'technical/candidate_prepare.py'
 expected={'upstream':'94212689921d9f2a5cd9177ea94ee1ca3ed1cabe3263c8cf2b3aa6e68662a695','reviewed_candidate':'a854177457933e48eece687c0407fda6006154e9dc8ab1746e045520d8dacfb0'}
 assert sha(orig.read_bytes())==expected['upstream'] and sha(candidate.read_bytes())==expected['reviewed_candidate'],'The upstream file/candidate must be the reviewed exact version'
 fns={'original':load('original_prepare',orig),'candidate':load('candidate_prepare',candidate)}
 m=json.loads((ROOT/'source-data/public_capture_manifest.json').read_text());roi=np.empty((84,512,512),np.uint8);spec={}
 for r in m['source_objects']:
  q=(a.object_dir/r['filename']).read_bytes()
  if len(q)==r['full_bytes']:
   z0,z1=r['depth_slice'];q=q[z0*128*128:z1*128*128]
  assert len(q)==r['captured_bytes'] and sha(q)==r['captured_sha256'],r['filename']
  v=np.frombuffer(q,np.uint8).reshape(-1,128,128)
  if r['specimen']=='roi':
   _,y,x=r['coordinates'];roi[:,(y-7)*128:(y-6)*128,(x-12)*128:(x-11)*128]=v
  else:spec[r['specimen']]=v.copy()
 spec['roi']=roi;fixtures={r['source_sha256']:r for r in m['fixtures']};rows=[]
 # Test exact source helper on all possible four-byte sums + randomized shapes.
 fn=fns['candidate']._mean4_uint8
 x=np.arange(1021,dtype=np.int16);parts=np.stack([np.clip(x-255*i,0,255).astype('u1') for i in range(4)])
 assert np.array_equal(parts.sum(axis=0,dtype=np.int16),x),'All 1,021 sums must be represented'
 block=np.tile(parts[:,None,:],(21,1,1));raw=np.rint(block.astype('f').reshape(21,4,1,1021).mean(1)).astype('u1');assert np.array_equal(fn(block),raw)
 g=np.random.default_rng(21213)
 for i in range(100):
  z=g.integers(0,256,size=(84,1+i%11,2+i%17),dtype='u1');z=z[:,::-1,:] if i%2 else z[:,:,::-1];ref=np.rint(z.astype('f').reshape(21,4,*z.shape[1:]).mean(1)).astype('u1');assert np.array_equal(fn(z),ref)
 for name,v in spec.items():
  digest=sha(v.tobytes());r=fixtures[digest];p=out/(name+'.zarr');p.mkdir();meta={'zarr_format':2,'shape':list(v.shape),'chunks':[v.shape[0],128,128],'dtype':'|u1','compressor':None,'filters':None,'fill_value':0,'order':'C','dimension_separator':'.'};(p/'.zarray').write_text(json.dumps(meta));(p/'.zattrs').write_text(json.dumps({'source_sha256':digest}))
  for y in range(0,v.shape[1],128):
   for x in range(0,v.shape[2],128):(p/f'0.{y//128}.{x//128}').write_bytes(np.ascontiguousarray(v[:,y:y+128,x:x+128]).tobytes())
  times={k:[] for k in fns};meta=None
  for i in range(a.repeats):
   for k in ('original','candidate') if i%2==0 else ('candidate','original'):
    dest=out/f'{name}-{k}-{i}.zarr';t=time.perf_counter();fns[k].prepare_isotropic_input(str(p),dest,workers=a.workers);times[k].append((time.perf_counter()-t)*1000)
    vout=np.asarray(open_node(str(dest),auth=None)['0'][:,:,:]);assert sha(vout.tobytes())==r['expected_sha256']
    md={q.relative_to(dest).as_posix():json.loads(q.read_text()) for q in dest.rglob('.z*') if q.is_file()}
    if meta is None:meta=md
    else:assert meta==md
  rows.append({'specimen':name,'source_sha256':digest,'output_sha256':r['expected_sha256'],'raw_times_ms':times,'median_ms':{k:statistics.median(v) for k,v in times.items()},'metadata_exact':True,'native_library':Path(vc_reader._reader.__file__).name})
 (out/'benchmark-results.json').write_text(json.dumps(rows,indent=2));print('All real input/output hashes, metadata and rounding tests passed; no network or submission.')
if __name__=='__main__':main()
