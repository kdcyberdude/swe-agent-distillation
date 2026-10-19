"""Reproduce native Dynamo's compiler-flag restoration with a CPU eager backend."""
import json
from pathlib import Path
import subprocess

from prepare_partition import HERE,sha,save


def check():
    code=r'''import hashlib,json,pathlib,torch
from torch._inductor import config
root=pathlib.Path(torch.__file__).parent
before=dict(deterministic=config.deterministic,batch_invariant=config.batch_invariant,global_deterministic=torch.are_deterministic_algorithms_enabled())
graphs=[]
def backend(graph,inputs):
    graphs.append(True)
    return graph.forward
fn=torch.compile(lambda x:x+1,backend=backend,fullgraph=True)
assert torch.equal(fn(torch.tensor([1.])),torch.tensor([2.]))
after=dict(deterministic=config.deterministic,batch_invariant=config.batch_invariant,global_deterministic=torch.are_deterministic_algorithms_enabled())
assert before==dict(deterministic=True,batch_invariant=True,global_deterministic=False)
assert after==dict(deterministic=False,batch_invariant=True,global_deterministic=False) and len(graphs)==1
snippets={}
for relative,needle in [('__init__.py','inductor_config.deterministic = mode'),('_dynamo/convert_frame.py','torch.use_deterministic_algorithms('),('_inductor/codegen/triton.py','"deterministic": config.deterministic or config.batch_invariant')]:
    path=root/relative;lines=path.read_text().splitlines();i=next(i for i,line in enumerate(lines) if needle in line)
    snippets[relative]=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),line=i+1,source='\n'.join(lines[max(0,i-3):i+5]))
print(json.dumps(dict(passed=True,before=before,after=after,CPU_graphs=len(graphs),backend='GraphModule.forward; no Inductor code generation',torch_version=torch.__version__,source=snippets,GPU_devices=0,model_startups=0)))
'''
    command=['docker','run','--rm','--read-only','--tmpfs','/tmp:rw,size=128m','--network','none','--cpus','1','--memory','1g',
        '-e','NVIDIA_VISIBLE_DEVICES=void','-e','CUDA_VISIBLE_DEVICES=','-e','OMP_NUM_THREADS=1','-e','TORCHINDUCTOR_DETERMINISTIC=1','-e','TORCHINDUCTOR_BATCH_INVARIANT=1',
        '--entrypoint','/usr/bin/python3','gemma-swe-adk-perf:0.30.0-split-v1','-c',code]
    run=subprocess.run(command,capture_output=True,text=True,timeout=45)
    receipt=dict(command=command,returncode=run.returncode,stdout=run.stdout,stderr=run.stderr,source_sha256=sha(Path(__file__).resolve()))
    save(HERE/'policy_restore_installed_CPU_v2.json',receipt)
    assert run.returncode==0,run.stderr
    print(run.stdout)


if __name__=='__main__':check()
