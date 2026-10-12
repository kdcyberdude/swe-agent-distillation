"""Extend retained route proof with complete newboot proposal/template wiring."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-vllm-batch-'


def ref(path):
    raw=path.read_bytes()
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def load(name):
    path=HERE/(PREFIX+name+'-v2.py')
    spec=importlib.util.spec_from_file_location('_final_'+name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prove():
    retained_path=HERE/(PREFIX+'CPUproof-v2.json')
    retained=json.loads(retained_path.read_text())
    assert retained['status']=='PASS'
    unchanged={path:digest for path,digest in retained['reviewed_new_source_sha256'].items()
        if path!=str((HERE/(PREFIX+'prepare-v2.py')).relative_to(ROOT))}
    assert all(ref(ROOT/path)['sha256']==digest for path,digest in unchanged.items())
    prepare=load('prepare')
    proposal=load('root-proposals')
    checks=[]
    def check(name,value):
        assert value,name
        checks.append(name)
    check('original_proposal_boot_model_stat_guards_entire_inverse',proposal._inverse==proposal._original)
    check('same_retained_authority_boot_guard_present',"native['boot_id']==interpreter['boot_id']==model['boot_id']==boot" in proposal._compiled)
    check('fresh2_metadata_names_and240manifest340queue',all(value in proposal._compiled for value in
        ['preparation-v2.json','parent-preparation-v2.json','dispatch-preparation-v2.json',"get('timeout_seconds')==240",'timeout_seconds=340']))
    fake_bundle=dict(model_bridge=dict(path='/CPU_MOCK/model.json',bytes=1,sha256='a'*64),
        native_library=dict(path='/CPU_MOCK/native.json',bytes=1,sha256='b'*64),
        interpreter=dict(path='/CPU_MOCK/interpreter.json',bytes=1,sha256='c'*64))
    current_ref=dict(path='/CPU_MOCK/current-prep.json',bytes=1,sha256='d'*64)
    review_ref=dict(path='/CPU_MOCK/root-review.json',bytes=1,sha256='e'*64)
    prepare.read_ref=lambda value:dict(path='/CPU_MOCK/native.so',stat=[1,2,3,4],sha256='f'*64)
    controls=prepare.control_values(fake_bundle,current_ref,review_ref)
    check('startup_fresh_model_DIAG_and_currentprep_bound',controls['startup']['root_model_identity_ref']==fake_bundle['model_bridge']
        and controls['startup']['root_current_boot_authority_preparation']==current_ref
        and controls['startup']['root_current_boot_authority_review_ref']==review_ref)
    check('native_ROOTidentity_bound_to_startup_and_parent',controls['startup']['root_native_library']==dict(
        path='/CPU_MOCK/native.so',stat=[1,2,3,4],sha256='f'*64)
        and controls['parent']['native_library_hash']==fake_bundle['native_library'])
    check('control_templates_explicitly_not_admissions',all(row['root_authorized_once'] is False for row in controls.values())
        and controls['startup']['root_lifecycle_admitted'] is False
        and controls['parent']['queue_lab_EX_handoff_admitted'] is False)
    old_runtime=json.loads((HERE/'grpo31-native-M2-cache-root-review-resume-20261011-root-runtime-authority-v1.json').read_text())
    check('same_original_M2_inputs_and_q_guard_held',all(controls['runtime'][key]==old_runtime[key]
        for key in ('operands','indices','seeds','original_completion_cap','request_wall_seconds','native_KV_pool_bytes','native_max_model_len')))
    producer=(HERE/(PREFIX+'boot-producer-v2.py')).read_text()
    check('current_model_fullhash_scope_remains_historical',"retained_root_full_hash_observed_boot_id=retained['boot_id']" in producer
        and 'current_full_payload_byte_identity_reverified=False' in producer)
    check('no_actual_framework_or_payload_import',all(name not in sys.modules for name in ('torch','triton','vllm','numpy')))
    names=['runtime','assembly','parent','worker','site','controller','helper','current-authority','boot-producer','prepare',
        'CPUproof','root-proposals','CPUproof-final']
    sources={str((HERE/(PREFIX+name+'-v2.py')).relative_to(ROOT)):ref(HERE/(PREFIX+name+'-v2.py'))['sha256'] for name in names}
    row=dict(schema='baseline32k_vllm_currentboot_COMPLETE_SOURCE_CPUproof_v2',status='PASS',
        retained_route_proof=ref(retained_path),unchanged_factory_sources_reverified=unchanged,
        retained_semantic_checks=len(retained['checks']),additional_checks=checks,
        reviewed_new_source_sha256=sources,actual_currentboot_identity_observation=False,
        GPU_calls=0,framework_imports=0,model_header_or_payload_reads=0,native_or_interpreter_payload_reads=0,
        actor_authority_issued=False,scope='Reused25 unchanged factory/boot checks plus new metadata leaf/controller template and original proposal inverse checks; synthetic identities are mocks only')
    path=HERE/(PREFIX+'CPUproof-final-v2.json')
    with path.open('x') as stream:
        stream.write(json.dumps(row,indent=2)+'\n')
    print(json.dumps(dict(status='PASS',retained_checks=25,additional_checks=len(checks),source_count=len(sources),GPU_calls=0)))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prove',action='store_true')
    args=parser.parse_args()
    if args.prove:
        prove()
    else:
        print('DEFAULT_OFF_FINAL_CURRENTBOOT_SOURCE_PROOF')
