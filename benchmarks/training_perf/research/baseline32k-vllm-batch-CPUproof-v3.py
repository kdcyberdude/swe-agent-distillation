"""Execute original identity/boot predicates with genuine receipts; no actor."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-vllm-batch-'


def ref(path):
    raw=path.read_bytes()
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def write(name,value):
    path=HERE/(PREFIX+name)
    with path.open('x') as stream:
        stream.write(json.dumps(value,indent=2,allow_nan=False)+'\n')
    return ref(path)


def load(name):
    path=HERE/(PREFIX+name+'-v3.py')
    spec=importlib.util.spec_from_file_location('_strict3_'+name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prove():
    started=time.monotonic()
    parent=load('parent')
    helper=load('helper')
    proposals=load('root-proposals')
    checks=[]
    def check(name,value):
        assert value,name
        checks.append(name)
    native_path=HERE/(PREFIX+'native-currentboot-v2.json')
    native=json.loads(native_path.read_text())
    tree=ast.parse(parent._compiled)
    run=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='run')
    native_checks=[node for node in ast.walk(run) if isinstance(node,ast.Call)
        and ast.unparse(node.func)=='require' and len(node.args)>1
        and isinstance(node.args[1],ast.Constant) and node.args[1].value=='Actual current-boot native full hash']
    live_checks=[node for node in ast.walk(run) if isinstance(node,ast.Call)
        and ast.unparse(node.func)=='require' and len(node.args)>1
        and isinstance(node.args[1],ast.Constant) and node.args[1].value=='Same admitted kernel boot']
    check('exact_original_native_and_live_boot_guards_present',len(native_checks)==len(live_checks)==1)
    native_predicate=compile(ast.fix_missing_locations(ast.Expression(native_checks[0].args[0])),
        '<original_native_fullhash_guard>','eval')
    live_predicate=compile(ast.fix_missing_locations(ast.Expression(live_checks[0].args[0])),
        '<original_live_boot_guard>','eval')
    check('actual_fresh_receipt_passes_original_guard',eval(native_predicate,dict(row=native,BOOT=parent.BOOT)))
    check('actual_live_boot_passes_original_guard',eval(live_predicate,dict(Path=Path,BOOT=parent.BOOT)))
    check('old_v2_constant_reproduces_actual_failure',not eval(native_predicate,dict(row=native,BOOT='16a0d926-5510-458c-b152-0d03b3cbc079')))
    old=json.loads((HERE/'grpo31-root-native-library-resume-20261011-result-v1.json').read_text())
    check('old_boot_receipt_still_rejected',not eval(native_predicate,dict(row=old,BOOT=parent.BOOT)))
    damaged=copy.deepcopy(native)
    damaged['read_bytes']-=1
    check('incomplete_full_hash_still_rejected',not eval(native_predicate,dict(row=damaged,BOOT=parent.BOOT)))
    damaged=copy.deepcopy(native)
    damaged['passed']=False
    check('failed_identity_still_rejected',not eval(native_predicate,dict(row=damaged,BOOT=parent.BOOT)))
    check('reboot_after_admission_still_rejected',not eval(live_predicate,dict(Path=Path,BOOT='wrong-future-boot')))
    check('entire_parent_body_inverse_except_declared_epoch',parent._compiled.replace(parent._after,parent._before)==parent._old_compiled)
    check('source_fixed_epoch_not_live_boot_tautology',parent.BOOT==parent._DECLARED_BOOT==native['boot_id']
        and 'Path(' not in parent._after)
    check('same_v2_actor_runtime_sources',"runtime-v2.py" in parent._route_new
        or "worker-v2.py" in parent._route_new)
    check('parent3_uses_new_parent_PREP',parent.PREPARATION.name==PREFIX+'parent-preparation-v3.json')
    check('same_cleanup_and_bounded_resources',all(value in parent._compiled for value in
        ['cleanup_function(lease, own, ops)(owner, out)','started + 190','330-(time.monotonic()-started)',"req['timeout_seconds'] == 240"]))
    check('v3_helper_only_adds_reviewed_source_map',"current().current_source_union(manifest,source)" in (HERE/(PREFIX+'helper-v3.py')).read_text())
    check('original_v2_model_build_still_called',"manifest=_v2_build(startup_ref,runtime_ref,manifest_id,port,output)" in (HERE/(PREFIX+'helper-v3.py')).read_text())
    check('proposals_preserve_all_original_guards',proposals._inverse3==proposals._v2_compiled)
    check('v3_proposals_use_new_parent_and_dispatch',"parent-preparation-v3.json" in proposals._compiled
        and "dispatch-preparation-v3.json" in proposals._compiled)
    check('no_framework_GPU_import',all(name not in sys.modules for name in ('torch','vllm','triton','numpy')))
    names=['parent','controller','helper','root-proposals','CPUproof']
    sources={str((HERE/(PREFIX+name+'-v3.py')).relative_to(ROOT)):ref(HERE/(PREFIX+name+'-v3.py'))['sha256'] for name in names}
    proof=write('CPUproof-v3.json',dict(schema='baseline32k_vllm_strict_declared_epoch_CPUproof_v3',
        status='PASS',checks=checks,seconds=time.monotonic()-started,reviewed_new_source_sha256=sources,
        actual_newboot_native_receipt=ref(native_path),old_v2_BOOT_reproduces_failure=True,
        no_actor_or_GPU_execution=True,no_framework_imports=True,no_new_payload_or_header_reads=True,
        scope='Exact original native-fullhash and live-boot expressions executed against genuine receipt and rejected negative controls; body source inverse and unchanged actor builder/source-union'))
    parent_prep=json.loads((HERE/(PREFIX+'parent-preparation-v2.json')).read_text())
    parent_prep['packet']['parent-v1.py']=ref(HERE/(PREFIX+'parent-v3.py'))
    parent_prep['packet']['wrapper-v1.py']=ref(HERE/(PREFIX+'controller-v3.py'))
    parent_prep['source_sha256'].update(sources)
    parent_prep.update(source_count=len(parent_prep['source_sha256']),source_proof_passed=True,
        source_proof=proof,declared_admitted_boot=parent.BOOT,
        v2_parent_failure_retained=True,dispatch_ready=False)
    parent_ref=write('parent-preparation-v3.json',parent_prep)
    dispatch=json.loads((HERE/(PREFIX+'dispatch-preparation-v2.json')).read_text())
    dispatch.update(runtime_parent_preparation=parent_ref,helper=ref(HERE/(PREFIX+'helper-v3.py')),
        wrapper=ref(HERE/(PREFIX+'controller-v3.py')),source_proof_passed=True,source_proof=proof,
        dispatch_ready=False)
    dispatch['source_sha256'].update(sources)
    dispatch['source_count']=len(dispatch['source_sha256'])
    dispatch_ref=write('dispatch-preparation-v3.json',dispatch)
    held=json.loads((HERE/(PREFIX+'manifest-PREP-v2.json')).read_text())
    held.update(schema='baseline32k_vllm_strict_epoch_MANIFEST_PREP_v3',
        status='HELD_FRESH_ROOT_REVIEW_AND_ACTOR_AUTHORITY',parent_preparation=parent_ref,
        dispatch_preparation=dispatch_ref,helper=ref(HERE/(PREFIX+'helper-v3.py')),
        controller=ref(HERE/(PREFIX+'controller-v3.py')),source_proof=proof,
        source_sha256=dispatch['source_sha256'],declared_admitted_boot=parent.BOOT,
        root_proposals=ref(HERE/(PREFIX+'root-proposals-v3.py')))
    held['queue']['argv'][1]=held['controller']['path']
    held_ref=write('manifest-PREP-v3.json',held)
    print(json.dumps(dict(status='PASS',checks=len(checks),manifest_PREP=held_ref,
        seconds=time.monotonic()-started,no_AP_issued=True,no_GPU_dispatched=True)))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prove',action='store_true')
    args=parser.parse_args()
    if args.prove:
        prove()
    else:
        print('DEFAULT_OFF_STRICT_DECLARED_EPOCH_PROOF')
