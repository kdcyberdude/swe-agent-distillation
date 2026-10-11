"""Focused unprofiled phase delta over the retained pure root/actor/queue fixture."""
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
P='e2b-grpo-B1-base-gemv-fusion-unprofiled-prep-resume-20261011-'
BASE=H/'e2b-grpo-B1-base-gemv-fusion-actor-root-prep-resume-20261011-proof-v1.py'
BASE_SHA='a085247334151d906f658627823cce8be2f8a3cc3f68da69c8c8f8500b8d72ea'


def fixture():
    raw=BASE.read_bytes();assert hashlib.sha256(raw).hexdigest()==BASE_SHA
    tree=ast.parse(raw);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='fixture')
    namespace=dict(__file__=str(BASE),H=H,P=P,BASE=H/'e2b-grpo-private-expand-root-assembly-resume-20261011-proof-v1.py',
        BASE_SHA='3240a8c38313e40266806e8992ee639562aecfc61fdbea00905eac2fefa30be0',
        ast=ast,copy=copy,hashlib=hashlib,json=json)
    source=ast.get_source_segment(raw.decode(),node)
    source=source.replace("'e2b_B1_base_epilogue_actual_root_assembly_cost_v1'", "'e2b_B1_unprofiled_actual_root_assembly_cost_v1'",1)
    source=source.replace("'e2b_B1_base_epilogue_root_assembly_decision_v1'", "'e2b_B1_unprofiled_root_assembly_decision_v1'",1)
    before="    inverse=source\n"
    extra="""    additional=[
      ("    products = ns['construct'](prep,review,identity,original,dispatch,interpreter,context,refs)",
       "    context['numerical']=load_ref(ns['NUMERICAL'])\\n    refs['actual_operand_numerical_prerequisite']=ns['NUMERICAL']\\n    products = ns['construct'](prep,review,identity,original,dispatch,interpreter,context,refs)"),
      ("    assembly_review_ref=ns['ref'](str(H/(P+'synthetic-independent.json')),assembly_review);ram[assembly_review_ref['path']]=ns['encoded'](assembly_review)",
       "    assembly_review.update(eligible_source_scope=ns['UNPROFILED_SCOPE'],unprofiled_pair_eligible=True,actual_operand_numerical_prerequisite=ns['NUMERICAL'])\\n    assembly_review_ref=ns['ref'](str(H/(P+'synthetic-independent.json')),assembly_review);ram[assembly_review_ref['path']]=ns['encoded'](assembly_review)"),
      ("    decision_ref=ns['ref'](str(H/(P+'synthetic-decision.json')),decision);ram[decision_ref['path']]=ns['encoded'](decision)",
       "    decision.update(fusion_phase='unprofiled_pair',actual_operand_numerical_prerequisite=ns['NUMERICAL'],root_authorized_unprofiled_after_actual_numerical=True)\\n    decision_ref=ns['ref'](str(H/(P+'synthetic-decision.json')),decision);ram[decision_ref['path']]=ns['encoded'](decision)"),
      ("    cost=dict(schema=", "    ram[ns['NUMERICAL']['path']]=read(ns['NUMERICAL']['path'])\\n    cost=dict(schema=")]
    for before,after in additional:assert source.count(before)==1;source=source.replace(before,after,1);changes.append((before,after))
    inverse=source
"""
    assert source.count(before)==1;source=source.replace(before,extra,1)
    exec(compile(source,str(BASE)+':unprofiled_fixture_delta','exec'),namespace)
    return namespace['fixture']()


def main():
    assert os.sched_getaffinity(0)=={45} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30));signal.alarm(120);sys.dont_write_bytecode=True
    began=time.monotonic();source_bytes=0;output=H/(P+'proof-v1.json'); root=H.parents[2]
    def audit(event,args):
        nonlocal source_bytes
        if event=='import':assert str(args[0]).split('.')[0] not in ('torch','triton','vllm','numpy','safetensors','transformers')
        if event in ('subprocess.Popen','os.system','socket.connect'):raise AssertionError('No actual external runtime')
        if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
        path=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2]
        write=isinstance(mode,str) and any(c in mode for c in ('w','a','x','+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if write:assert path==output,'Only new owned proof receipt';return
        assert not path.is_relative_to(root/'models') and not path.is_relative_to(root/'benchmarks/results')
        assert path.suffix not in ('.safetensors','.so','.bin') and not str(path).startswith(('/proc/','/dev/'))
        if path.is_file():
            size=path.stat().st_size;assert size<=2*2**20 and source_bytes+size<=64*2**20;source_bytes+=size
    sys.addaudithook(audit)
    inherited,local=fixture(); ns=local['ns']; products=local['products']; numerical=local['context']['numerical']
    assert inherited['passed'] and ns['_inverse']==ns['_original']
    plan=products['plan'];assert plan['fusion_phase']=='unprofiled_pair' and plan['fusion_numerical_prerequisite']==ns['NUMERICAL']
    assert products['manifest']['label']=='e2b_grpo_B1_base_epilogue_unprofiled_graph1_actor_resume_20261011_gpu0_v1'
    assert plan['source_sha256']=={**local['prep']['source_sha256'],ns['PREP']['path']:ns['PREP']['sha256']} and len(plan['source_sha256'])==155
    assert local['review']['unprofiled_pair_eligible'] is False and local['assembly_review']['unprofiled_pair_eligible'] is True
    # Actual actor predicates again on an already cached RAM plan, with one field changed at a time.
    rejected=[]
    old_raw=local['ram'][ns['NUMERICAL']['path']]
    for key,value in [('passed',False),('binding_sha256','f'*64),('original_identity',{}),
                      ('actual_post_request_GPU_replay_operands',False),('native_candidate_FP32_conditioning_passed',False)]:
        bad=copy.deepcopy(numerical);bad[key]=value;raw=ns['encoded'](bad)
        ref=ns['ref'](ns['NUMERICAL']['path'],bad);local['ram'][ns['NUMERICAL']['path']]=raw
        bad_plan=copy.deepcopy(plan);bad_plan['fusion_numerical_prerequisite']=ref
        try:local['actor_ns']['current_gate'](bad_plan,local['prep'],ns['PREP'])
        except ValueError:rejected.append('actual_worker_'+key)
        else:raise AssertionError('Unqualified current actor prerequisite accepted')
    local['ram'][ns['NUMERICAL']['path']]=old_raw
    for key,value in [('projection_count',74),('GPU_replay_ordinal_delta',0),('performance_qualified',True)]:
        context=copy.deepcopy(local['context']);context['numerical'][key]=value
        try:ns['construct'](local['prep'],local['review'],local['identity'],local['original'],local['dispatch'],local['interpreter'],context,local['refs'])
        except ValueError:rejected.append('new_constructor_'+key)
        else:raise AssertionError('Incomplete numerical scope accepted')
    # Exact native source already disables diagnostic state/copies/ordinals by the phase flag.
    actor_prefix='e2b-grpo-B1-base-gemv-fusion-actor-prep-resume-20261011-'
    binding=(H/(actor_prefix+'binding-v1.py')).read_text();runtime=(H/(actor_prefix+'runtime-v1.py')).read_text()
    assert "capture_operands=plan['fusion_phase']=='represented_operands'" in runtime
    tree=ast.parse(binding)
    install=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='install')
    implementation=next(n for n in ast.walk(install) if isinstance(n,ast.FunctionDef) and n.name=='implementation')
    blocks=[n for n in ast.walk(implementation) if isinstance(n,ast.If) and ast.unparse(n.test)=='capture_operands']
    assert len(blocks)==1
    guarded=ast.unparse(blocks[0]);assert "state['ordinal'].add_(1)" in guarded and '.copy_(' in guarded
    loaded=next(n for n in ast.walk(install) if isinstance(n,ast.FunctionDef) and n.name=='register')
    assert 'if not capture_operands:' in ast.unparse(loaded) and 'continue' in ast.unparse(loaded)
    for name in ('baseline','numerical_gate'):
        function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        assert isinstance(function.body[0],ast.If) and "not _ACTIVE['capture_operands']" in ast.unparse(function.body[0])
        assert isinstance(function.body[0].body[0],ast.Return)
    record=dict(schema='e2b_B1_unprofiled_root_assembly_source_proof_v1',source_review_passed=True,passed=True,blockers=[],
        gates=dict(whole_original_pure_constructor_inverse=True,exact_original154_and155_plan=True,
            physical_main_RAM_create_only_five_products=True,both_actual_current_gate_layers_and_queue_validate=True,
            old_diagnostic_review_immutable_new_independent_scope=True,exact_actual_numerical_ref_and_predicate=True,
            unprofiled_diagnostic_states_copies_ordinals_disabled=True,original_request_owner_identity_lease_cleanup_resources=True),
        focused_negatives=rejected,inherited_negatives=inherited['negative_controls'],
        numeric_prerequisite=ns['NUMERICAL'],actor_preparation=ns['PREP'],original_actor_review=ns['REVIEW'],
        reviewed_source_sha256=local['prep']['source_sha256'],outputs=ns['OUTPUTS'],future_cost=ns['FUTURE_COST'],
        assembly_review_required_scope=ns['UNPROFILED_SCOPE'],actual_outputs=0,GPU_framework_model_header_DSO_trace_archive_calls_or_bytes=0,
        root_authority_or_dispatch_issued=False,performance_qualified=False,quality_qualified=False,whole_cycle_qualified=False,
        resource=dict(CPU=45,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_bytes=2**30,seconds=time.monotonic()-began,
            source_metadata_bytes=source_bytes,source_metadata_max=64*2**20,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        source_hash_collaborator='Same exact154 published source-token map; compact retained numerical/identity metadata and RAM outputs use real SHA. Root current source hashing remains required.')
    with output.open('x') as stream:json.dump(record,stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\n')
    signal.alarm(0);print(json.dumps(dict(passed=True,gates=len(record['gates']),focused_negatives=len(rejected),inherited_negatives=len(inherited['negative_controls']),resources=record['resource'])))


if __name__=='__main__':main()
