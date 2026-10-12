"""Held N1 graph scheduling on the verified reverse-placement-cache route."""
import sys
if __name__=='__main__' and '--run' not in sys.argv:
    print('{"default_off":true,"GPU_calls":0}');raise SystemExit
import ast,hashlib,importlib.util,uuid
from pathlib import Path
from types import FunctionType,SimpleNamespace
HERE=Path(__file__).resolve().parent;ENTRY=Path(__file__).resolve()
PREFIX='sft31-astra-current-attention-graph-training-resume-20261011-'
REVERSE='sft31-astra-reverse-prefetch-resume-20261011-'
PREP=HERE/(PREFIX+'preparation-v4.json');APS={'candidate':HERE/(PREFIX+'admitted-candidate-v4.json')}

def pinned_load(path,digest,name):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError('Frozen source provider '+str(path))
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
prior=pinned_load(HERE/(REVERSE+'worker-v2.py'),'d03cbd5f48b00f77fb8937a31790514a9050a0fd768c09e9c2f5a4ea881e9ede','private_verified_reverse_N1')
COST,QUALIFICATION=prior.COST,prior.QUALIFICATION
require,sha,metadata,pinned,load,provider=prior.require,prior.sha,prior.metadata,prior.pinned,prior.load,prior.provider
bounded_budget,require_reverse,reverse_counts,reverse_runtime=prior.bounded_budget,prior.require_reverse,prior.reverse_counts,prior.reverse_runtime

def graph_ready(ready,plan):
    """Intercept the private Ready factory BEFORE placement/cache composition."""
    private=prior.reverse_ready(ready,plan)
    native_factory=private.build_route;namespace=dict(native_factory.__globals__)
    original_NS=namespace['NS'];candidate=load(HERE/(PREFIX+'candidate-v4.py'),'actual_held_graph_training_V4')
    def finish_factory(*args,**kwargs):
        result=original_NS(*args,**kwargs)
        if args or not {'runtime','run','namespace','route','binding','dispatch','mlp'}<=set(kwargs):return result
        require(not getattr(result,'graph_factory_intercept_before_combined',False),'Exactly one final Ready graph interception')
        candidate.bind_route(result,plan['job_label'],plan['numerical_capture']['attempt_id'],
            phases=tuple(plan['numerical_capture']['contract']['attention_graph']['phases']),root_admitted=True)
        result.route.raw_training_ready=result.namespace['raw_training_ready']
        result.graph_factory_intercept_before_combined=True
        return result
    namespace['NS']=finish_factory
    private.build_route=FunctionType(native_factory.__code__,namespace,'build_route')
    return private

namespace={**vars(prior),**globals()}
for name in ('endpoint_source','capture_tensor_source','run','main'):
    namespace[name]=FunctionType(getattr(prior,name).__code__,namespace,name)
source=prior._source
admission_source=ast.get_source_segment(source,next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='admission'))
a="set(capture) == {'contract', 'root_source_review', 'root_cost', 'current_authority'}"
b="set(capture) == {'contract', 'root_source_review', 'root_cost', 'current_authority', 'attempt_id'}"
require(admission_source.count(a)==1,'Exact additional root attempt field')
admission_source=admission_source.replace(a,b,1)
a="    capture = plan['numerical_capture']"
b=a+"\n    require(uuid.UUID(hex=capture['attempt_id']).hex==capture['attempt_id'], 'Root fresh attempt UUID')"
require(admission_source.count(a)==1,'Actual root attempt validation seam');admission_source=admission_source.replace(a,b,1)
exec(compile(admission_source,__file__+':root_attempt_envelope_only','exec'),namespace)
build_source=ast.get_source_segment(source,next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='build_route'))
for a,b in (("PREFIX + 'observer-v1.py'","PREFIX + 'observer-v4.py'"),("namespace['_ready'] = reverse_ready(ready, plan)","namespace['_ready'] = graph_ready(ready, plan)")):
    require(build_source.count(a)==1,'Exact pre-combined graph/observer provider seam');build_source=build_source.replace(a,b,1)
exec(compile(build_source,__file__+':pre_combined_Ready_graph_intercept','exec'),namespace)
for name in ('admission','build_route','endpoint_source','capture_tensor_source','run','main'):globals()[name]=namespace[name]
if __name__=='__main__':main()
