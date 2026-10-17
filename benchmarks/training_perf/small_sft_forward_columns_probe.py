"""Three compiled low-shared-memory tile screens; no training qualification."""
import inspect
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
import small_sft_forward_width as width
import small_sft_forward_resources_probe as parent

CONFIGS={'n32_m32_w4':(32,32,4),'n16_m16_w8':(16,16,8),'n16_m32_w8':(32,16,8)}

def replace_exact(source,edits):
    changed=source
    for before,after in edits:
        if changed.count(before)!=1:raise ValueError('Exact retained source required')
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(edits):inverse=inverse.replace(after,before,1)
    assert inverse==source
    return changed

candidate=ModuleType('columns_private_candidate')
candidate.__dict__.update(CONFIGS=CONFIGS,native=width.native,source=width.source)
text=replace_exact(inspect.getsource(width.forward),[
    ('rows, contraction, warps = CONFIGS[case]','rows, columns, warps = CONFIGS[case]'),
    ('rows, 64, contraction, num_warps=warps','rows, columns, 64, num_warps=warps')])
exec(compile(text,__file__+':forward','exec'),candidate.__dict__)

def cpu_check():
    import torch
    torch.set_num_threads(2)
    original=candidate.native
    cases=0
    try:
        for label,(rows,columns,warps) in CONFIGS.items():
            for length in (17,65):
                q=torch.arange(length*8*512).reshape(1,length,8,512).bfloat16()
                shared=torch.zeros(1,length,1,512,dtype=torch.bfloat16).expand_as(q)
                counts=torch.zeros_like(q,dtype=torch.uint8)
                class Kernel:
                    def __getitem__(self,grid):
                        def launch(query,key,value,y,lse,tokens,*args,**kwargs):
                            assert args[6:]==(rows,columns,64)
                            assert kwargs==dict(num_warps=warps,num_stages=1,enable_fp_fusion=False)
                            assert grid==((length+rows-1)//rows,8)
                            for b in range(grid[0]):
                                a,z=b*rows,min((b+1)*rows,tokens)
                                y[:,a:z]=query[:,a:z];counts[:,a:z]+=1
                            lse.zero_()
                            return None
                        return launch
                candidate.native=lambda:SimpleNamespace(kernel=lambda:Kernel())
                y,_,_=candidate.forward(torch,q,shared,shared,case=label)
                assert torch.equal(y,q) and bool(torch.all(counts==1));cases+=1
        assert not torch.cuda.is_initialized()
        print(dict(CPU_cases=cases,source_inverse=True,CUDA_initialized=False))
    finally:candidate.native=original


def main():
    changed=replace_exact(inspect.getsource(parent.main),[
        ('import small_sft_forward_resources as candidate','candidate = _columns_candidate'),
        ("native_cases = {'native_w16': (64, 16), 'native_m32w8': (32, 8), 'native_m32w16': (32, 16)}",'native_cases = {}')])
    scope={**vars(parent),'_columns_candidate':candidate,'__doc__':__doc__}
    exec(compile(changed,__file__+':screen','exec'),scope)
    scope['main']()

if __name__=='__main__':
    if sys.argv[1:]==['--cpu-check']:cpu_check()
    else:main()
