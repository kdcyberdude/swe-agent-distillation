"""CPU-only v2 PREP proof: exact candidate inverse, allowed probe changes, overlap rejection."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import sys

resource.setrlimit(resource.RLIMIT_AS,(2**30,)*2)
H=Path(__file__).resolve().parent
P='grpo31-vllm-megakernel-resume-20261011-fusion-'
def load(name):
    path=H/(P+name+'-v2.py');spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
candidate=load('candidate')
old=(H/(P+'candidate-v1.py')).read_text();new=(H/(P+'candidate-v2.py')).read_text()
helper=ast.get_source_segment(new,next(n for n in ast.parse(new).body if isinstance(n,ast.FunctionDef) and n.name=='require_disjoint'))
restored=new.replace('\n'+helper+'\n\n','',1).replace('        require_disjoint(operands)',
    "        if len({a.data_ptr() for a in operands})!=6:\n            raise ValueError('Disjoint input/output allocations required')")
assert restored==old
class Operand:
    def __init__(self,pointer,count=5376):self.pointer=pointer;self.count=count
    def data_ptr(self):return self.pointer
    def numel(self):return self.count
    def element_size(self):return 2
base=65536
positive=[Operand(base+i*10752) for i in range(6)]
candidate.require_disjoint(positive)
negative=[]
for index,offset in ((1,0),(1,16),(1,10736),(3,16)):
    operands=[Operand(base+i*10752) for i in range(6)]
    operands[index]=Operand(operands[index-1].pointer+offset)
    try:candidate.require_disjoint(operands)
    except ValueError:negative.append({'operand':index,'byte_offset':offset,'rejected':True})
    else:raise AssertionError('Overlapping contiguous view accepted')
for fn in (lambda:candidate.bind(None,None),lambda:candidate.compile_candidate(None,arch='sm_89')):
    try:fn()
    except RuntimeError:pass
    else:raise AssertionError('Default enabled')
probe1=(H/(P+'probe-v1.py')).read_text();probe2=(H/(P+'probe-v2.py')).read_text()
expected=probe1.replace('int(line.split()[1])*1024>2**30','int(line.split()[1])*1024>4*2**30').replace("b'1GiB hostRSS", "b'4GiB hostRSS")
expected=expected.replace('fusion-candidate-v1.py','fusion-candidate-v2.py').replace("schema='native31b_norm_chain_fusion_operation_v1'","schema='native31b_norm_chain_fusion_operation_v2'")
expected=expected.replace('            timing=None','            timing=None;graph_timing=None')
expected=expected.replace('                    actual_actor_compiler_fusion_unknown=True)','                    actual_actor_compiler_fusion_unknown=True,host_enqueue_gaps_included=True)\n                graph_timing=graph_screen(torch,baseline,fused,stock,actual)')
expected=expected.replace('comparison=comparison,timing=timing))','comparison=comparison,timing=timing,graph_timing=graph_timing))')
expected=expected.replace('        graph=False,model_weights_loaded=False,KV_cache_changed=False)','        graph="matched_eager_and_captured_operation_only",host_RSS_cap_bytes=4*2**30,queue_RAM_cap_bytes=4*2**30,\n        model_weights_loaded=False,KV_cache_changed=False)')
oldload="    candidate=importlib.util.module_from_spec(spec);spec.loader.exec_module(candidate)"
newload=oldload+"\n    graph_path=Path(__file__).with_name('grpo31-vllm-megakernel-resume-20261011-fusion-graphs-v2.py')\n    graph_spec=importlib.util.spec_from_file_location('held_norm_graphs',graph_path)\n    graph_module=importlib.util.module_from_spec(graph_spec);graph_spec.loader.exec_module(graph_module)\n    graph_screen=graph_module.graph_screen"
expected=expected.replace(oldload,newload)
assert probe2==expected
kernel=H/(P+'norms-v1.cu')
proof1=json.loads((H/(P+'proof-v1.json')).read_text())
assert hashlib.sha256(kernel.read_bytes()).hexdigest()==proof1['source_pins'][str(kernel)]['sha256']
for name in ('candidate','probe','graphs','proof'):
    ast.parse((H/(P+name+'-v2.py')).read_text())
assert not any(x in sys.modules for x in ('torch','vllm','triton'))
report=dict(passed=True,status='PREP_CPU_ONLY',GPU_calls=0,compiled=False,kernel_unchanged=True,
    candidate_whole_source_inverse=True,probe_exact_allowed_changes=True,overlap_negative_checks=negative,
    adjacent_ranges_accepted=True,host_RSS_cap_bytes=4*2**30,queue_RAM_cap_bytes=4*2**30,
    wall_seconds=180,nvcc_seconds=90,allocator_cap_bytes=4*2**30,
    graph_scope='Separate native-three-explicit-call and candidate operation graphs; actualactorfusioncoverage held',
    graph_runtime_validated=False,numerical_tolerances_unchanged=True,
    sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [kernel]+[H/(P+n+'-v2.py') for n in ('candidate','probe','graphs','proof')]})
(H/(P+'proof-v2.json')).write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
