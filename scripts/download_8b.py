import concurrent.futures,hashlib,json,subprocess
from pathlib import Path
root=Path('.local-runtime'); manifest=root/'manifest-8b.json'; r=json.loads(manifest.read_text()); blobs=root/'models/blobs'
for b in [r['config']]+r['layers']:
 target=blobs/b['digest'].replace(':','-'); url='https://registry.ollama.ai/v2/library/qwen3/blobs/'+b['digest']
 if target.exists() and target.stat().st_size==b['size']: continue
 if b['size']>100000000:
  size=b['size']; n=4; stride=(size+n-1)//n
  def fetch(i):
   lo=i*stride; hi=min(size-1,(i+1)*stride-1); p=root/f'qwen3-8b.part{i}'
   subprocess.run(['curl','-fLsS','--retry','3','--connect-timeout','20','--max-time','1800','--range',f'{lo}-{hi}',url,'-o',str(p)],check=True)
   assert p.stat().st_size==hi-lo+1
   return p
  with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool: parts=list(pool.map(fetch,range(n)))
  with target.open('wb') as out:
   for p in parts:
    with p.open('rb') as f:
     while block:=f.read(8*1024*1024): out.write(block)
    p.unlink()
 else: subprocess.run(['curl','-fLsS','--max-time','90',url,'-o',str(target)],check=True)
 assert 'sha256:'+hashlib.file_digest(target.open('rb'),'sha256').hexdigest()==b['digest']
 print('verified',b['digest'],flush=True)
p=root/'models/manifests/registry.ollama.ai/library/qwen3/8b';p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(manifest.read_bytes())
print('8B ready',flush=True)
