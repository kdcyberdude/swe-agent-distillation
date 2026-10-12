"""CPU-only negative tests; synthetic input, no proposed authority files emitted."""
import copy,importlib.util,json,sys,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent;P='grpo31-vllm-megakernel-resume-20261011-scheduler-'
path=H/(P+'root-proposals-v1.py');s=importlib.util.spec_from_file_location('proposal_helper',path)
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
checks=[]
def check(name,ok):
    assert ok,name
    checks.append(name)
with tempfile.TemporaryDirectory(prefix='profile-proposal-proof-') as temp:
    inputs=dict(schema='grpo31_profile_root_proposal_inputs_v1',manifest_id='RESUMHEADPP1PROPOSALCPUPROOF',
       port=18899,child_CPU_affinity=[0,1],parent_CPU_affinity=2,isolated_queue_GPU_indices=list(range(6)),
       root_authority_output_prefix=temp+'/root-',existing_root_refs={})
    result=m.propose(inputs)
    check('no_admission_or_enqueue',result['proposal_only'] and not result['admission_issued'] and not result['enqueue_performed'])
    check('all_admission_flags_false',all(not row.get('root_authorized_once',False) and not row.get('source_review_passed',False) and not row.get('root_lifecycle_admitted',False) for row in result['proposals'].values()))
    check('native_original_requests_preserved',result['proposals']['runtime']['seeds']==[2026092900,2026092901] and result['proposals']['runtime']['original_completion_cap']==2048 and result['proposals']['runtime']['native_max_model_len']==32768)
    check('140_230_240_exact_envelope',[result['proposals']['startup']['root_runtime_limits'][k] for k in ('child_wall_seconds','parent_wall_seconds','queue_wall_seconds')]==[140,230,240])
    check('all6_isolation_GPU0_only',result['queue_resources']['gpu_indices']==list(range(6)) and result['queue_resources']['loaded_gpu_indices']==[0])
    check('original_manifest_builder_required','--assemble' in result['manifest_build']['argv'] and result['manifest_build']['requires_root_issued_startup_and_runtime_refs'])
    check('source_union_assembled_without_manual_reconstruction',result['source_union_count']>=461)
    check('current_identity_no_payload_reads',result['current_stat_checks']['payload_bytes_read']==0)
    check('no_authority_files_written',list(Path(temp).iterdir())==[])
    for key,value in [('isolated_queue_GPU_indices',[0]),('child_CPU_affinity',[0,0]),('manifest_id','OLD'),('port',1)]:
        bad=copy.deepcopy(inputs);bad[key]=value
        try:m.propose(bad)
        except ValueError:check('reject_'+key,True)
        else:raise AssertionError('Invalid proposal accepted: '+key)
    bad=copy.deepcopy(inputs)
    old_review=m.checked(m.CONTROL_REFS['startup'])['independent_source_review_ref']
    bad['target_paths']={name:ref['path'] for name,ref in result['target_refs'].items()}
    bad['target_paths']['review']=old_review['path'];bad['existing_root_refs']={'review':old_review}
    try:m.propose(bad)
    except ValueError:check('old_review_cannot_authorize_new_sources',True)
    else:raise AssertionError('Old review accepted for successor')
check('no_framework_imported','torch' not in sys.modules)
out=dict(status='PASS',checks=checks,source_union_count=result['source_union_count'],
    payload_bytes_read=0,authority_issued=False,GPU_actions=0,scope='Proposal helper only; no authority files emitted')
(H/(P+'root-proposals-proof-v1.json')).write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
