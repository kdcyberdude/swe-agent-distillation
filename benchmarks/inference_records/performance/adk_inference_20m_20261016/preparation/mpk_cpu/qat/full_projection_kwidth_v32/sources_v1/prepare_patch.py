"""Minimal original o_proj K-width admission patch, no arithmetic/runtime ABI edit."""
from pathlib import Path
import difflib,hashlib,json
BASE=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v9/source')
CHANGES={
 'python/mirage/mpk/persistent_kernel.py':('k in (5376,21504)','(k in (5376,21504) or (n==5376 and k in (8192,16384)))'),
 'src/kernel/task_register.cc':('(k==5376 || k==21504)','(k==5376 || k==21504 || (n==5376 && (k==8192 || k==16384)))')}
def patched():
 out=[]
 for name,(old,new) in CHANGES.items():
  text=(BASE/name).read_text()
  if text.count(old)!=1:raise ValueError('Exact stage9 guard anchor differs')
  out.append((name,text,text.replace(old,new)))
 return out
def patch():return ''.join(''.join(difflib.unified_diff(a.splitlines(True),b.splitlines(True),fromfile='a/'+name,tofile='b/'+name)) for name,a,b in patched())
if __name__=='__main__':
 here=Path(__file__).parent;sha=lambda s:hashlib.sha256(s.encode()).hexdigest();(here/'original_oproj_kwidth.patch').write_text(patch());(here/'patch_contract.json').write_text(json.dumps({'base':str(BASE),'old_source_sha256':{str(BASE/name):sha(a) for name,a,b in patched()},'new_source_sha256':{name:sha(b) for name,a,b in patched()},'patch_sha256':sha(patch()),'ABI_changed':False,'new_shapes_only':[[5376,8192],[5376,16384]],'native256_still_rejected':True,'TaskDesc_output_capacity_unchanged':3},indent=2)+'\n')
