"""Focused B1 root-helper delta; reuse exact prior RAM actor/queue fixture."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

H=Path(__file__).resolve().parent
P='e2b-grpo-B1-base-gemv-fusion-actor-root-prep-resume-20261011-'
BASE=H/'e2b-grpo-private-expand-root-assembly-resume-20261011-proof-v1.py'
BASE_SHA='3240a8c38313e40266806e8992ee639562aecfc61fdbea00905eac2fefa30be0'

def fixture():
    raw=BASE.read_bytes();assert hashlib.sha256(raw).hexdigest()==BASE_SHA
    original=raw.decode();source=original
    changes=[("P = 'e2b-grpo-private-expand-root-assembly-resume-20261011-'","P = '"+P+"'"),
        ("worker_path=H/'e2b-grpo-private-expand-actor-resume-20261011-worker-v1.py'", "worker_path=H/'e2b-grpo-B1-base-gemv-fusion-actor-prep-resume-20261011-worker-v1.py'"),
        ('e2b_private_expand_actual_root_assembly_cost_v1','e2b_B1_base_epilogue_actual_root_assembly_cost_v1'),
        ('e2b_private_expand_root_assembly_decision_v1','e2b_B1_base_epilogue_root_assembly_decision_v1')]
    for before,after in changes:assert source.count(before)==1;source=source.replace(before,after,1)
    before="""    tree=ast.parse(worker_source);wanted={'require','metadata','packet_rebind','external_owner_contract','current_gate'}
    body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in wanted]
    class SourcePath(RAMPath):
        def read_bytes(self):return ram[str(self)] if str(self) not in writes else writes[str(self)]
        def stat(self):return types.SimpleNamespace(st_size=len(self.read_bytes()))
    actor_ns=dict(json=json,os=types.SimpleNamespace(environ={'CUDA_VISIBLE_DEVICES':ns['UUID']}),Path=SourcePath,hashlib=Hashes,
        UUID=ns['UUID'],PREPARATION=SourcePath(ns['PREP']['path']))
    exec(compile(ast.Module(body=body,type_ignores=[]),str(worker_path)+':actual-current-gate','exec'),actor_ns)"""
    after="""    # Compile the real thin B1 worker; preserve both actual current_gate layers.
    worker_ns=dict(__name__='_source_only_B1_current_gate',__file__=str(worker_path))
    exec(compile(worker_source,str(worker_path),'exec'),worker_ns)
    class SourcePath(RAMPath):
        def read_bytes(self):return ram[str(self)] if str(self) not in writes else writes[str(self)]
        def stat(self):return types.SimpleNamespace(st_size=len(self.read_bytes()))
    actor_ns={**worker_ns,'json':json,'os':types.SimpleNamespace(environ={'CUDA_VISIBLE_DEVICES':ns['UUID']}),
        'Path':SourcePath,'hashlib':Hashes,'PREPARATION':SourcePath(ns['PREP']['path'])}
    for name in ('require','metadata','packet_rebind','external_owner_contract','_current_gate','current_gate'):
        f=worker_ns[name];cloned=types.FunctionType(f.__code__,actor_ns,name,f.__defaults__,f.__closure__)
        cloned.__kwdefaults__=f.__kwdefaults__;actor_ns[name]=cloned
    item=prep['fusion_operation_readout'];ram[item['path']]=read(item['path'])
    assert len(ram[item['path']])==item['bytes'] and hashlib.sha256(ram[item['path']]).hexdigest()==item['sha256']"""
    assert source.count(before)==1;source=source.replace(before,after,1);changes.append((before,after))
    inverse=source
    for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
    assert inverse==original
    tree=ast.parse(source);tree.body=tree.body[:-1]
    run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    assert isinstance(run.body[-1],ast.Return) and ast.unparse(run.body[-1].value)=='result'
    run.body[-1]=ast.parse('return result, locals()').body[0]
    scope=dict(__name__='_B1_root_fixture_only',__file__=str(BASE))
    exec(compile(ast.fix_missing_locations(tree),str(BASE)+':B1_identity_current_gate_inverse','exec'),scope)
    return scope['run']()

def main():
    assert os.sched_getaffinity(0)=={45} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30));signal.alarm(120);sys.dont_write_bytecode=True
    started=time.monotonic();read_bytes=0;output=H/(P+'proof-v1.json')
    root=H.parents[2]
    def audit(event,args):
        nonlocal read_bytes
        if event=='import':assert str(args[0]).split('.')[0] not in ('torch','triton','vllm','numpy','safetensors','transformers')
        if event in ('subprocess.Popen','os.system','socket.connect'):raise AssertionError('No external runtime')
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
        path=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2]
        write=isinstance(mode,str) and any(c in mode for c in ('w','a','x','+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if write:assert path==output,'Only owned proof receipt';return
        assert not path.is_relative_to(root/'models') and not path.is_relative_to(root/'benchmarks/results')
        assert path.suffix not in ('.safetensors','.so','.bin') and not str(path).startswith(('/proc/','/dev/'))
        if path.is_file():
            size=path.stat().st_size;assert size<=2*2**20 and read_bytes+size<=32*2**20;read_bytes+=size
    sys.addaudithook(audit)
    old,local=fixture();ns=local['ns'];prep=local['prep'];products=local['products']
    assert old['passed'] is True and len(prep['source_sha256'])==154
    assert products['plan']['source_sha256']=={**prep['source_sha256'],ns['PREP']['path']:ns['PREP']['sha256']}
    assert len(products['plan']['source_sha256'])==155
    assert products['plan']['fusion_phase']=='represented_operands' and products['plan']['fusion_numerical_prerequisite'] is None
    assert ns['_inverse']==ns['_original']
    negatives=[]
    def reject(prep_value=prep,review_value=local['review']):
        try:ns['construct'](prep_value,review_value,local['identity'],local['original'],local['dispatch'],local['interpreter'],local['context'],local['refs'])
        except (ValueError,KeyError):return
        raise AssertionError('Unsafe diagnostic contract accepted')
    for field,value in (('fusion_phase','unprofiled_pair'),('fusion_numerical_prerequisite',{'passed':True}),('fusion_operation_readout',{'path':'invented'})):
        bad=copy.deepcopy(prep);bad['root_plan_skeleton'][field]=value;reject(bad);negatives.append(field)
    bad=copy.deepcopy(local['review']);bad['unprofiled_pair_eligible']=True;reject(review_value=bad);negatives.append('independent_first_phase_scope')
    assert all(products['authority'][k] is False for k in ('actual_actor_runtime_earned','performance_qualified','quality_qualified','whole_cycle_qualified'))
    assert not any(name in sys.modules for name in ('torch','triton','vllm','numpy','safetensors'))
    helper=H/(P+'assemble-v1.py');raw=helper.read_bytes()
    record=dict(schema='e2b_B1_root_assembly_source_proof_v1',passed=True,source_review_passed=True,blockers=[],
        gates=dict(whole_original_assembly_inverse=True,exact_154_actor_union_and_155_plan=True,
            original_full_root_main_RAM_create_only_five_products=True,actual_both_current_gate_layers_and_queue_validate=True,
            original_fresh_identity_owner_queue_interpreter_lease_port_guards=True,only_represented_operand_phase=True,
            original_GPU0_3CPU_50GiB_240_480_500_envelope=True,physical_defaultoff_and_no_runtime_promotion=True),
        additional_negative_controls=negatives,inherited_negative_controls=old['negative_controls'],
        inherited_proof=dict(path=str(BASE),sha256=BASE_SHA),actor_preparation=ns['PREP'],independent_actor_review=ns['REVIEW'],
        identity_receipt=ns['IDENTITY'],interpreter_identity=ns['INTERPRETER_IDENTITY'],
        reviewed_source_sha256=prep['source_sha256'],helper=dict(path=str(helper),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),
        outputs=ns['OUTPUTS'],future_cost=ns['FUTURE_COST'],actual_admission_outputs=0,
        actual_payload_header_DSO_trace_archive_framework_GPU_queue_lease_service_calls_or_bytes=0,
        source_digest_collaborator='Exact published154 source tokens; real compact metadata and generated-output SHA. Root must independently rehash current sources.',
        resource=dict(CPU=45,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_bytes=2**30,seconds=time.monotonic()-started,
            seconds_max=120,source_metadata_bytes=read_bytes,source_metadata_bytes_max=32*2**20,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        dispatch_allowed=False,actual_actor_operand_qualified=False,actor_gain_or_quality_promoted=False)
    with output.open('x') as f:f.write(json.dumps(record,indent=2,sort_keys=True)+'\n')
    signal.alarm(0)
    print(json.dumps(dict(passed=True,gates=len(record['gates']),negatives=len(negatives)+len(old['negative_controls']),source_metadata_bytes=read_bytes)))

if __name__=='__main__':main()
