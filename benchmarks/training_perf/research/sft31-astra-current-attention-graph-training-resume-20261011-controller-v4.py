"""Original reverse N1 controller plus exact graph barriers/joins/count reader."""
import sys
if __name__=='__main__' and '--run' not in sys.argv:
    print('{"default_off":true,"GPU_calls":0}');raise SystemExit
import ast,hashlib,importlib.util,os
from pathlib import Path
os.environ['NUMEXPR_MAX_THREADS']=os.environ['NUMEXPR_NUM_THREADS']='4'
HERE=Path(__file__).resolve().parent;ENTRY=Path(__file__).resolve()
PREFIX='sft31-astra-current-attention-graph-training-resume-20261011-'
p=HERE/'sft31-astra-reverse-prefetch-resume-20261011-controller-v2.py'
REVERSE_CONTROLLER_SHA='93286b0138db3f1d74a7af717425567313755fbdef7a3cea94280082d8297a43'
if hashlib.sha256(p.read_bytes()).hexdigest()!=REVERSE_CONTROLLER_SHA:raise ValueError('Frozen verified reverse controller')
spec=importlib.util.spec_from_file_location('verified_reverse_controller',p);prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
source=prior._v2_source
old='sft31-astra-reverse-prefetch-resume-20261011-'
source=source.replace(old,PREFIX).replace("PREFIX+'worker-v2.py'","PREFIX+'worker-v4.py'").replace("PREFIX+'observer-v1.py'","PREFIX+'observer-v4.py'").replace('rank{i}.reverse.json','rank{i}.graph.json')
anchor="    exec(compile(verifier,str(ENTRY)+':native_complete_one_Adam_verifier','exec'),namespace)"
extra="    verifier=exact_change(verifier, ((\"== 2 * c['raw_gathers'] + 2 * (n + 1)\",\"== 2 * c['raw_gathers'] + 2 * (n + 1) + 2\"),))\n"
if source.count(anchor)!=1:raise ValueError('Exact extra two graph-boundary FSDP drains')
source=source.replace(anchor,extra+anchor,1)
source=source.replace('REVERSE_PREFETCH_ADAM1_COMPLETED_ALL_QUALIFICATION_HELD','LOCAL_ATTENTION_GRAPH_REVERSE_ADAM1_COMPLETED_ALL_QUALIFICATION_HELD')
namespace={**vars(prior),**globals(),'__name__':'held_graph_controller'}
exec(compile(source,__file__+':native_N1_plus_exact_two_extra_joins','exec'),namespace)
for name in ('load','definition','exact_change','verify_captures','compose','run','main'):globals()[name]=namespace[name]
if __name__=='__main__':main()
