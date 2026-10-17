"""Prepare exact native256 callback guard support; never imports CUDA/Torch.

This does not enable mixed-thread persistent routing. No global worker toggle.
"""
from pathlib import Path
import difflib,hashlib,json
BASE=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v8/source')
HEADER=Path('include/mirage/persistent_kernel/tasks/common/gemma31b_native_cta_rows_v11.cuh')
def digest(text):return hashlib.sha256(text.encode()).hexdigest()
def replace_once(text,old,new):
    if text.count(old)!=1:raise ValueError('Pinned source anchor differs: '+old[:100])
    return text.replace(old,new)
def changes():
    # The existing generic native template already parameterizes threads in all
    # native loads/MMA/reduction/layout expressions. Change only admission guards.
    path=BASE/HEADER
    if not path.exists():
        matches=list((BASE/'include').rglob(HEADER.name))
        if len(matches)!=1:raise ValueError('Unique pinned native CTA header required')
        path=matches[0]
    old=path.read_text()
    new=replace_once(old,'static_assert(threads==128,"Native-selected256 variants remain unsupported");','static_assert(threads==128 || threads==256,"Original native CTA threads only");')
    new=replace_once(new,'if(blockDim.x!=128 || blockDim.y!=1','if(blockDim.x!=threads || blockDim.y!=1')
    return [(path.relative_to(BASE),old,new)]
def make_patch():
    return ''.join(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile='a/'+str(path),tofile='b/'+str(path))) for path,old,new in changes())
if __name__=='__main__':
    here=Path(__file__).parent;delta=changes();patch=make_patch();(here/'native256_callback.patch').write_text(patch)
    (here/'source_contract.json').write_text(json.dumps({'base':str(BASE),'inputs':{str(BASE/p):digest(a) for p,a,b in delta},'outputs':{str(p):digest(b) for p,a,b in delta},'patch_sha256':digest(patch),'scope':'Native128/256 template callback guards only; mixed worker routing and registrar remain unavailable. Do not GPU execute without scheduler implementation and new admission.'},indent=2)+'\n')
