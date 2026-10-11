"""Canonical-header successor: actual unchanged worker source-map predicates."""
import ast,hashlib,json,os,resource,time
from pathlib import Path
from types import ModuleType
H=Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research')
P='grpo31-native-TP2-peer-probe-queue-output-recovery-resume-20261011-'
def ref(p):
    b=p.read_bytes();assert len(b)<=2*2**20;return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
def main():
    start=time.monotonic();resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30));assert os.sched_getaffinity(0)=={44} and os.environ['CUDA_VISIBLE_DEVICES']==''
    p=H/(P+'worker-v2.py');raw=p.read_text();original=(H/(P+'worker-v1.py')).read_text()
    assert raw.replace("PREP=Path(str(PREFIX)+'preparation-v2.json')","PREP=Path(str(PREFIX)+'preparation-v1.json')")==original
    m=ModuleType('_TP2_canonical_source');m.__file__=str(p);exec(compile(raw,str(p),'exec'),vars(m))
    pp=H/(P+'preparation-v2.json');prep=json.loads(pp.read_text());old=json.loads((H/(P+'preparation-v1.json')).read_text())
    assert m.PREP==pp and prep['future_command'][6]==str(p) and len(prep['source_sha256'])==66
    assert prep['job_label']==old['job_label'] and prep['limits']==old['limits'] and prep['cases']==old['cases'] and prep['native_environment']==old['native_environment']
    expected=dict(old['source_sha256']);expected.pop(str(H/(P+'worker-v1.py')));expected[str(p)]={k:v for k,v in ref(p).items() if k!='path'}
    alias=old['CUDA_enum_source_repair']['header']['path'];canonical=str(Path(alias).resolve());expected[canonical]=expected.pop(alias);assert expected==prep['source_sha256']
    fn=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='preflight')
    loop=next(n for n in fn.body if isinstance(n,ast.For) and ast.unparse(n.target)=='(p, want)')
    guard=fn.body[fn.body.index(loop)-1];g=dict(vars(m),prep=prep);source_reads=[]
    actual_pin=m.pin
    def pin(q):source_reads.append(str(q));return actual_pin(q)
    g['pin']=pin;code=compile(ast.fix_missing_locations(ast.Module(body=[guard,loop],type_ignores=[])),'exact_native_source_gate','exec');exec(code,g)
    assert len(source_reads)==66 and len(set(source_reads))==66 and all(Path(p)==Path(p).resolve() for p in source_reads)
    bad=dict(g,prep=dict(prep,source_sha256={alias:prep['source_sha256'][canonical]}));prior=len(source_reads)
    try:exec(code,bad)
    except ValueError:pass
    else:raise AssertionError('Noncanonical header alias must reject')
    assert len(source_reads)==prior
    oldproof=json.loads((H/(P+'proof-v1.json')).read_text());assert oldproof['passed'] and oldproof['negatives']==4
    output=dict(schema='grpo31_native_TP2_canonical_header_source_proof_v2',passed=True,source_review_passed=True,blockers=[],gates=4,negatives=1,
        worker=ref(p),preparation=ref(pp),source_paths=66,source_bytes_hashed=sum(v['bytes'] for v in prep['source_sha256'].values()),
        original_source_map_guard_and_loop_executed=True,all_source_paths_canonical=True,old_alias_rejected_before_bytes=True,
        reused_output_enum_launcher_controls=ref(H/(P+'proof-v1.json')),launcher=ref(H/(P+'launch-v1.py')),
        actual_framework_GPU_queue_library_binary_model_payload_lease_service_actions=0,all_runtime_qualification_held=True,
        resource=dict(CPU=44,math_threads=1,CUDA_VISIBLE_DEVICES='',wall_seconds=time.monotonic()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    out=H/(P+'proof-v2.json');assert not out.exists();out.write_text(json.dumps(output,indent=2,sort_keys=True)+'\n');print(json.dumps(output))
if __name__=='__main__':main()
