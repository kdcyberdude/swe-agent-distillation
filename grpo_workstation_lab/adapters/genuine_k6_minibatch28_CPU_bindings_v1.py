"""Create-only conditional source/runtime/root bindings; no live admission."""
import copy
import hashlib
import json
from pathlib import Path

R=Path(__file__).resolve().parents[2];G=R/'grpo_workstation_lab';D=G/'reports';A=G/'adapters'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path):return json.loads(Path(path).read_text())
def binding(path):return {'path':str(path),'sha256':sha(path)}
def create(path,text):
 with path.open('x') as stream:stream.write(text)
 return binding(path)
def publish(name,value):return create(D/name,json.dumps(value,sort_keys=True,indent=2)+'\n')


def main():
 old=load(D/'qatrecomputed_engineering_update_v27_CPU_candidate.json')
 cpu=json.loads((D/'genuine_k6_minibatch28_actual_CPU_preflight_v1.stdout').read_text().splitlines()[-1])
 runtime=cpu['runtime_contract'];contract={key:value for key,value in runtime.items() if key not in ('base_sha256','policy_version','next_policy_version','learning_rate','maximum_segment_tokens','backward_only','prepared_sha256','provenance_sha256','resume_state_sha256','sampling_record_sha256','selected_segment_indices','original_segment_counts','original_action_denominators','maximum_selected_segment_tokens')}
 assert runtime['selected_segments']==6 and runtime['selected_actions']==1867 and cpu['cuda_initialized'] is False
 rb=publish('genuine_K6_minibatch28_actual_runtime_contract_CPU_v1.json',{'kind':'genuine_K6_minibatch28_actual_runtime_contract_CPU_v1','runtime_contract':runtime,'actual_CPU_preflight':cpu,'CUDA_initialized':False,'runtime_admission':False,'canonical_matched_policy_qualified':False})
 sources=dict(old['source_sha256'])
 paths=[Path(__file__),A/'qatrecomputed_engineering_minibatch_update_v28.py',A/'k6_minibatch_engineering_restore_only_v28.py',G/'tests/test_genuine_k6_minibatch28_CPU_v1.py',D/'genuine_k6_minibatch28_CPU_v1.stdout',D/'genuine_k6_minibatch28_CPU_v1.stderr',D/'genuine_k6_minibatch28_actual_CPU_preflight_v1.stdout',D/'genuine_k6_minibatch28_actual_CPU_preflight_v1.stderr',D/'genuine_K6_minibatch28_selection_CPU_v1.json',Path(rb['path']),D/'qatrecomputed_engineering_update_v27_CPU_candidate.json']
 for path in paths:sources[str(path.relative_to(R))]=sha(path)
 O=G/'experiments/K6MINIBATCHENGINEERINGUPDATE28A';RESTORE=G/'experiments/K6MINIBATCHENGINEERINGRESTOREONLY28'
 registry=G/'orchestration/genuine_K6_minibatch_engineering_admissions_v28.json'
 command=copy.deepcopy(old['pending_command_argv'])
 command=[value.replace('qatrecomputed_engineering_update_v27.py','qatrecomputed_engineering_minibatch_update_v28.py').replace('K6ENGINEERINGUPDATE26B','K6MINIBATCHENGINEERINGUPDATE28A').replace('engineering26-p1','engineering28-minibatch-p1').replace('29770','29772') for value in command]
 selection=binding(D/'genuine_K6_minibatch28_selection_CPU_v1.json')
 packet=copy.deepcopy(old)
 packet.update(kind='genuine_K6_minibatch_engineering_update_v28_CPU_candidate',entry=binding(A/'qatrecomputed_engineering_minibatch_update_v28.py'),contract=contract,runtime_contract=runtime,source_sha256=sources,source_count=len(sources),CPU_tests_passed=4,CPU_seconds=.780,CPU_stdout=binding(D/'genuine_k6_minibatch28_CPU_v1.stdout'),CPU_stderr=binding(D/'genuine_k6_minibatch28_CPU_v1.stderr'),CPU_scope='real130 complete-call uniform selection, original normalization, expected PPO loss/preclip gradient, selected raw audit and weighted-denominator tamper guard, unchanged coremath/JSON facade',serializer_only_delta_verified=False,minibatch_scope_verified=True,user_minibatch_scope_authorization_pending=True,admission_registry=str(registry),pending_command_argv=command,minibatch_selection=selection,actual_CPU_preflight=cpu,runtime_contract_record=rb,audit='Exactly6 selected complete real calls/1867 actual action scores and original behavior/rewards/positions/original and N-weighted advantage; no borrowing prior130 audit as parity proof',limitations=['Unbiased loss and pre-global-clip gradient in mathematical expectation; no claim that fixed sample or nonlinear clipped AdamW step equals full130.','Canonical matched-policy qualification remains false.','Conditional user scope authorization and actual GPU/update/export/all6 zero-step restore pending.'])
 packet['genuine_K6']={'rollouts':6,'segments':6,'sampled_actions':1867,'original_segments':130,'original_actions':44754,'original_action_denominators':[11606,3929,9001,9171,3563,7484],'original_segment_counts':[24,22,24,24,22,14],'selected_segment_indices':[16,6,16,11,13,6],'rewards':[1,1,0,1,1,1],'parallel_rounds':1,'rank_real_segment_counts':[1]*6,'maximum_combined_tokens':13003,'token_truncation':False}
 pb=publish('qatrecomputed_engineering_minibatch_update_v28_CPU_candidate.json',packet)
 template=load(D/'genuine_K6_engineering27_serializer_retry_root_binding_template_v1.json')
 template.update(kind='genuine_K6_minibatch28_root_binding_template_v1',actual_runtime_contract=runtime,exact_source_sha256=sources,update_source_record=pb,user_minibatch_scope_authorization_pending=True,minibatch_selection=selection,restore_binding_scope='separate new minibatch28 restore template',status='CPUready_user_scope_choice_independent_sampling_review_rootlive_admission_pending')
 for key in ('restore_CPU_packet','restore_command_argv','restore_manifest_template','restore_retry_binding_pending'):template.pop(key,None)
 template['update_command_argv']=[value.replace('qatrecomputed_engineering_update_v27.py','qatrecomputed_engineering_minibatch_update_v28.py').replace('K6ENGINEERINGUPDATE26B','K6MINIBATCHENGINEERINGUPDATE28A').replace('engineering26-p1','engineering28-minibatch-p1').replace('29770','29772') for value in template['update_command_argv']]
 template['update_resource_request'].update(artifact_root=str(O),ports=[29772],timeout_seconds=1800)
 decision=template['engineering_decision_template'];decision.update(kind='genuine_K6_minibatch_engineering_decision_v28',runtime_contract=runtime,minibatch_scope_authorized=True,authorization_scope='Root may create only after explicit user selects smaller genuine K6 minibatch',selection=selection)
 review=template['execution_review_template'];review.update(kind='genuine_K6_minibatch_engineering_update_v28_review',source_sha256=sources,runtime_contract=runtime,review_scope='Substantial uniform whole-call sampler reviewed independently; unchanged objective/kernel/export/restore source review reused only within unchanged scope.')
 review['prerequisite_sha256']['minibatch_sampling']=selection['sha256']
 record=copy.deepcopy(next(iter(template['admission_registry_template']['admissions'].values())))
 record.update(run_id=O.name,unit='grpo-lab-k6minibatchengineeringupdate28a.service',source_sha256=sources,runtime_contract=runtime,launcher_manifest_path=str(O/'manifest.json'))
 record['prerequisites']['minibatch_sampling']=selection
 template['admission_registry_template']={'kind':'genuine_K6_minibatch_engineering_admissions_v28','admissions':{str(O/'updated'):record}}
 tb=publish('genuine_K6_minibatch28_root_binding_template_v1.json',template)
 restore=load(D/'k6_engineering_restore_only_v27_CPU_candidate.json')
 restore.update(kind='k6_minibatch_engineering_restore_only_v28_CPU_candidate',entry=binding(A/'k6_minibatch_engineering_restore_only_v28.py'),source_sha256=sources,source_count=len(sources),runtime_contract=runtime,optimizer_steps=0,canonical_matched_policy_qualified=False,restore_source_additions_sha256={str(path.relative_to(R)):sha(path) for path in paths},CPU_tests_passed=4,CPU_scope='New selected6 raw audit/weight/denominator proof plus unchanged all6 state/RNG/step1/zero-extra-step restore code',updated_export=str(O/'updated'),restore_output=str(RESTORE),minibatch_selection=selection)
 restore['pending_command_argv']=[value.replace('k6_engineering_restore_only_v27.py','k6_minibatch_engineering_restore_only_v28.py').replace('K6ENGINEERINGRESTOREONLY27','K6MINIBATCHENGINEERINGRESTOREONLY28').replace('K6ENGINEERINGUPDATE26B','K6MINIBATCHENGINEERINGUPDATE28A').replace('29771','29773') for value in restore.get('pending_command_argv',[])]
 rpb=publish('k6_minibatch_engineering_restore_only_v28_CPU_candidate.json',restore)
 rt=load(D/'genuine_K6_engineering27_restore_root_binding_template_v1.json')
 rt.update(kind='genuine_K6_minibatch28_restore_root_binding_template_v1',actual_runtime_contract=runtime,exact_source_sha256=sources,restore_CPU_packet=rpb,update_source_record=pb)
 rt['restore_command_argv']=[value.replace('k6_engineering_restore_only_v27.py','k6_minibatch_engineering_restore_only_v28.py').replace('K6ENGINEERINGRESTOREONLY27','K6MINIBATCHENGINEERINGRESTOREONLY28').replace('29771','29773') for value in rt['restore_command_argv']]
 manifest=rt['restore_manifest_template']
 manifest.update(kind='k6_minibatch_engineering_restore_only_parent_manifest_v28',id=RESTORE.name,unit='grpo-lab-k6minibatchengineeringrestoreonly28.service',source_sha256={**manifest['source_sha256'],**sources},update_dir=str(O/'updated'))
 manifest['resource_request'].update(artifact_root=str(RESTORE),ports=[29773],timeout_seconds=1500)
 rtb=publish('genuine_K6_minibatch28_restore_root_binding_template_v1.json',rt)
 source=(G/'orchestration/launch_genuine_K6_engineering27_retry_parent_v1.py').read_text()
 source=source.replace('qatrecomputed_engineering_update_v27_CPU_candidate.json','qatrecomputed_engineering_minibatch_update_v28_CPU_candidate.json').replace(sha(D/'qatrecomputed_engineering_update_v27_CPU_candidate.json'),pb['sha256']).replace('genuine_K6_engineering27_serializer_retry_root_binding_template_v1.json','genuine_K6_minibatch28_root_binding_template_v1.json').replace(sha(D/'genuine_K6_engineering27_serializer_retry_root_binding_template_v1.json'),tb['sha256']).replace('K6ENGINEERINGUPDATE26B','K6MINIBATCHENGINEERINGUPDATE28A').replace('genuine_K6_engineering_admissions_v27.json','genuine_K6_minibatch_engineering_admissions_v28.json').replace('grpo-lab-k6engineeringupdate26b.service','grpo-lab-k6minibatchengineeringupdate28a.service')
 start=source.index('def independent_review(');end=source.index('\n\ndef build(',start)
 source=source[:start]+'''def independent_review(path,sha,packet):
    report=c.checked(path,sha)
    c.require(report.get('kind')=='genuine_K6_minibatch_engineering_update_v28_independent_CPU_source_review_v1'
        and report.get('status')=='pass' and report.get('source_sha256')==packet['source_sha256']
        and report.get('runtime_contract')==packet['runtime_contract']
        and report.get('canonical_matched_policy_qualified') is False,
        'Exact independent complete-call sampling/source/runtime review required')
    return report
'''+source[end:]
 source=source.replace("packet['CPU_tests_passed']==2 and packet['serializer_only_delta_verified'] is True","packet['CPU_tests_passed']==4 and packet['minibatch_scope_verified'] is True")
 source=source.replace("    if args.execute:\n        c.require(all(","    if args.execute:\n        c.require(args.minibatch_scope_authorized,'Explicit user choice of smaller genuine K6 minibatch is required')\n        c.require(all(")
 source=source.replace('genuine_K6_engineering_update_parent_manifest_v26','genuine_K6_minibatch_engineering_update_parent_manifest_v28').replace('all44754_real_actions_audited_before_optimizer','all1867_selected_real_actions_audited_before_optimizer').replace('parent_engineering_decision_v26.json','parent_minibatch_engineering_decision_v28.json').replace('parent_typed_engineering_execution_review_v26.json','parent_typed_minibatch_engineering_execution_review_v28.json').replace('genuine_K6_engineering_admissions_v26','genuine_K6_minibatch_engineering_admissions_v28')
 source=source.replace("'genuine_behavior_provenance':packet['prepared_provenance']}","'genuine_behavior_provenance':packet['prepared_provenance'], 'minibatch_sampling':packet['minibatch_selection']}")
 source=source.replace("parser.add_argument('--engineering-review',type=Path);","parser.add_argument('--minibatch-scope-authorized',action='store_true');parser.add_argument('--engineering-review',type=Path);")
 source=source.replace('Root reuses unchanged26 independent source/runtime review plus focused27 actual inherited JSON serializer/progress check, bound to immutable actualBW20, originalbehavior and currentowner/resources. Canonical parity remains unqualified; no independent GPU or numerical pass is invented.','Root binds new independent complete-call sampling/source/runtime review and reuses unchanged factory25 objective/kernel/export/restore proofs; explicit user minibatch scope authorization, actualBW20, original130 provenance and current owner/resources required. Canonical parity remains unqualified.')
 ub=create(G/'orchestration/launch_genuine_K6_minibatch28_parent_v1.py',source)
 rs=(G/'orchestration/launch_genuine_K6_engineering27_restore_parent_v1.py').read_text()
 for oldtext,newtext in [('launch_genuine_K6_engineering27_retry_parent_v1','launch_genuine_K6_minibatch28_parent_v1'),('K6ENGINEERINGRESTOREONLY27','K6MINIBATCHENGINEERINGRESTOREONLY28'),('k6_engineering_restore_only_v27_CPU_candidate.json','k6_minibatch_engineering_restore_only_v28_CPU_candidate.json'),(sha(D/'k6_engineering_restore_only_v27_CPU_candidate.json'),rpb['sha256']),('genuine_K6_engineering27_restore_root_binding_template_v1.json','genuine_K6_minibatch28_restore_root_binding_template_v1.json'),(sha(D/'genuine_K6_engineering27_restore_root_binding_template_v1.json'),rtb['sha256']),('genuine_K6_engineering_admissions_v26','genuine_K6_minibatch_engineering_admissions_v28'),('k6_engineering_restore_only_v27','k6_minibatch_engineering_restore_only_v28'),('parent_engineering_decision_v26.json','parent_minibatch_engineering_decision_v28.json'),('parent_typed_engineering_execution_review_v26.json','parent_typed_minibatch_engineering_execution_review_v28.json')]:rs=rs.replace(oldtext,newtext)
 rlb=create(G/'orchestration/launch_genuine_K6_minibatch28_restore_parent_v1.py',rs)
 print(json.dumps({'update_CPU_candidate':pb,'runtime':rb,'update_template':tb,'restore_CPU_candidate':rpb,'restore_template':rtb,'update_launcher':ub,'restore_launcher':rlb,'source_count':len(sources),'GPU_admitted':False}))


if __name__=='__main__':main()
