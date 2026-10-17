from pathlib import Path
import hashlib,json,shutil,sys
src,dst=map(Path,sys.argv[1:]);src=src.resolve();dst.mkdir(parents=True,exist_ok=True)
files=[];external=[]
for f in sorted(src.rglob('*')):
 if not f.is_file():continue
 r=f.relative_to(src)
 if any(p in ('cache','tmp','barriers') for p in r.parts):continue
 external_only=f.suffix in ('.pt','.gz','.nsys-rep','.sqlite') or 'traces' in r.parts
 keep=f.suffix in ('.json','.jsonl','.txt','.log','.py','.cu','.patch') or r.parts[0]=='sources'
 if not (external_only or keep):continue
 h=hashlib.sha256()
 with f.open('rb') as fp:
  for b in iter(lambda:fp.read(8*1024*1024),b''):h.update(b)
 row={'path':str(r),'source':str(f),'bytes':f.stat().st_size,'sha256':h.hexdigest()}
 if external_only:external.append(row);continue
 target=dst/r;target.parent.mkdir(parents=True,exist_ok=True)
 if target.exists():assert target.read_bytes()==f.read_bytes(),str(target)
 else:shutil.copyfile(f,target)
 files.append(row)
(dst/'retention_manifest.json').write_text(json.dumps({'files':files,'external_files':external,'scope':'Lightweight evidence retained; tensors, profiles and caches stay on artifact disk.'},indent=2)+'\n')
print(json.dumps({'retained_files':len(files),'external_files':len(external),'destination':str(dst)}))
