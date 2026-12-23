"""Optional public-data fetcher and offline verification. No sign-in, no upload.
Runs only when a contributor explicitly invokes it; input license CC BY-NC.
A network/authorization error stops the operation; do not bypass restrictions.
"""
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen,Request
import argparse,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
HOST="vesuvius-challenge-open-data.s3.amazonaws.com"
def checked_payload(r,b):
 if len(b)==r['full_bytes']:
  z0,z1=r['depth_slice']; b=b[z0*128*128:z1*128*128]
 if len(b)!=r['captured_bytes'] or hashlib.sha256(b).hexdigest()!=r['captured_sha256']:
  raise ValueError("source length or SHA256 mismatch: "+r['filename'])
 return b
def main():
 a=argparse.ArgumentParser()
 a.add_argument('--object-dir',type=Path,required=True)
 a.add_argument('--verify-only',action='store_true',help='Check existing files; no network access')
 args=a.parse_args();root=args.object_dir.resolve()
 if args.verify_only and not root.is_dir():raise FileNotFoundError(root)
 root.mkdir(parents=True,exist_ok=True)
 manifest=json.loads((ROOT/'source-data/public_capture_manifest.json').read_text())
 for r in manifest['source_objects']:
  n=r['filename']
  if Path(n).name!=n:raise ValueError("invalid manifest filename")
  path=root/n
  if path.exists():
   checked_payload(r,path.read_bytes());print('verified',n);continue
  if args.verify_only:raise FileNotFoundError(path)
  u=r['source_url'];parsed=urlparse(u)
  if parsed.scheme!='https' or parsed.hostname!=HOST or parsed.username or parsed.password or parsed.query:
   raise ValueError("unexpected public source URL")
  # Only named public object, bounded to declared size. No credentials or retry.
  with urlopen(Request(u,headers={'User-Agent':'Vesuvius-pooling-reproduction/1.0'}),timeout=90) as response:
   if urlparse(response.geturl()).hostname!=HOST:raise ValueError("unexpected redirect")
   b=response.read(r['full_bytes']+1)
  if len(b)!=r['full_bytes']:raise ValueError("unexpected full object size")
  data=checked_payload(r,b)
  tmp=path.with_suffix(path.suffix+'.partial')
  with tmp.open('xb') as f:f.write(data)
  tmp.replace(path);print('downloaded, verified',n)
 print('All public input payloads match the manifest.')
if __name__=='__main__':main()
