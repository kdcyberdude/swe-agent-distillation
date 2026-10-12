"""Create-only root assembly for held N1 graph diagnostic; no dispatch."""
import sys
if __name__=='__main__' and '--run' not in sys.argv:
    print('{"default_off":true,"queue_GPU_calls":0}');raise SystemExit
import hashlib,importlib.util,uuid
from pathlib import Path
HERE=Path(__file__).resolve().parent
p=HERE/'sft31-astra-reverse-prefetch-resume-20261011-assemble-v2.py'
REVERSE_ASSEMBLER_SHA='b8c6fc9a98853d872107e735813c9d42434673b3f7edb8f33a57150fe2650a84'
if hashlib.sha256(p.read_bytes()).hexdigest()!=REVERSE_ASSEMBLER_SHA:raise ValueError('Frozen create-only root assembler')
spec=importlib.util.spec_from_file_location('reverse_root_assembler',p);prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
source=prior._source.replace('sft31-astra-reverse-prefetch-resume-20261011-','sft31-astra-current-attention-graph-training-resume-20261011-')
for a,b in (("'preparation-v2.json'","'preparation-v4.json'"),("'worker-v2.py'","'worker-v4.py'"),("'controller-v2.py'","'controller-v4.py'"),("args.arm+'-v2.json'","args.arm+'-v4.json'"),
 ("numerical_capture=dict(contract=prep['capture_contract'],**refs)","numerical_capture=dict(contract=prep['capture_contract'],attempt_id=uuid.uuid4().hex,**refs)"),
 ('Check current-route reverse raw prefetch on original warm/reset/Adam1 with compact terminal finite metadata. ','Check bounded local attention graph capture/replay on exact reverse-prefetch warm/reset/Adam1; setup costs retained, compact FP32 terminal finite metadata. ')):
    if a not in source:raise ValueError('Exact graph root assembly seam '+a)
    source=source.replace(a,b)
namespace={**vars(prior),**globals(),'__name__':'held_graph_root_assembly','__file__':__file__}
exec(compile(source,__file__+':graph_identity_attempt_only','exec'),namespace)
for name in ('PREP','ENTRY','PREFIX','require','load','write','construct','manifest','main'):globals()[name]=namespace[name]
if __name__=='__main__':main()
