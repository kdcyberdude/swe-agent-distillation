"""Create additive engineering26 CPU/source/runtime and typed root templates only."""
from pathlib import Path
import ast
import contextlib
import datetime
import hashlib
import io
import json
import os
import re
import subprocess
import sys
from argparse import Namespace
ROOT=Path(__file__).resolve().parents[2];LAB=ROOT/'grpo_workstation_lab'
sys.path.insert(0,str(LAB/'adapters'));sys.path.insert(0,str(ROOT))
import qatrecomputed_engineering_update_v26 as learner
import k6_engineering_restore_only_v26 as restore
import torch

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for piece in iter(lambda:f.read(1<<20),b''):h.update(piece)
    return h.hexdigest()
def link(path):return {'path':str(path),'sha256':digest(path)}
def write(path,value):
    with path.open('x') as f:json.dump(value,f,indent=2,sort_keys=True);f.write('\n')

prepared=LAB/'experiments/K6MATCHEDCASTINPUTSCPU1/prepared/prepared_rollouts.json'
provenance=prepared.with_name('prepared_rollouts_provenance.json')
update_output=LAB/'experiments/K6ENGINEERINGUPDATE26A/updated'
args=Namespace(base=learner.BASE,rollouts=prepared,provenance=provenance,output=update_output,
    resume=None,policy_version='base',next_policy_version='engineering26-p1',
    base_sha256=restore.controls.CHECKPOINT_SHA,maximum_segment_tokens=32768,
    learning_rate=1e-5,backward_only=False,preflight=True)
# Execute the necessary focused suite and retain its exact output.
proc=subprocess.run([str(ROOT/'benchmarks/.venv/bin/python'),str(LAB/'tests/test_genuine_K6_engineering_v26.py')],
    capture_output=True,text=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
stdout=LAB/'reports/genuine_K6_engineering26_CPU.stdout';stderr=LAB/'reports/genuine_K6_engineering26_CPU.stderr'
stdout.open('x').write(proc.stdout);stderr.open('x').write(proc.stderr)
if proc.returncode:raise RuntimeError(proc.stderr)
with contextlib.redirect_stdout(io.StringIO()) as capture:learner.update(args)
preflight=json.loads(capture.getvalue());runtime=learner.runtime_contract(args)
assert preflight['cuda_initialized'] is False and preflight['runtime_contract']==runtime
runtime_path=LAB/'reports/genuine_K6_engineering26_actual_runtime_contract_CPU_v1.json'
write(runtime_path,{'kind':'genuine_K6_engineering26_actual_runtime_contract_CPU_v1','runtime_contract':runtime,
    'actual_CPU_preflight':preflight,'command_inputs':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
    'CUDA_initialized':torch.cuda.is_initialized(),'optimizer_steps':0,'canonical_matched_policy_qualified':False})
admission_source=LAB/'reports/genuine_K6_engineering26_effective_admission_CPU.py'
restore_source=LAB/'reports/genuine_K6_engineering26_effective_restore_preflight_CPU.py'
admission_source.open('x').write(ast.unparse(learner._admission_tree)+'\n')
restore_source.open('x').write(ast.unparse(restore._preflight_tree)+'\n')
# Reuse unchanged source closure, never inherited candidate prose/status fields.
prior=LAB/'reports/qat_recomputed_serial_update_v25_CPU_candidate.json'
pins=dict(json.loads(prior.read_text())['source_sha256'])
new_files=[Path(__file__),Path(learner.__file__),Path(restore.__file__),
    LAB/'tests/test_genuine_K6_engineering_v26.py',stdout,stderr,runtime_path,admission_source,restore_source,
    prior,LAB/'reports/genuine_K6_cross_backend_engineering_cycle_feasibility_v1.json']
for path in new_files:pins[str(path.relative_to(ROOT))]=digest(path)
for path,sha in pins.items():
    if digest(ROOT/path)!=sha:raise RuntimeError('Source closure changed: '+path)
now=datetime.datetime.now(datetime.timezone.utc).isoformat()
update_command=[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--nproc-per-node=6','--max-restarts=0',
    '--master-addr=127.0.0.1','--master-port=29768',str(learner.__file__),'--base',str(args.base),
    '--rollouts',str(prepared),'--provenance',str(provenance),'--output',str(update_output),
    '--policy-version','base','--next-policy-version','engineering26-p1','--base-sha256',args.base_sha256,
    '--learning-rate','1e-5','--maximum-segment-tokens','32768']
restore_manifest=LAB/'experiments/K6ENGINEERINGRESTOREONLY26/manifest.json'
restore_command=[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--nproc-per-node=6','--max-restarts=0',
    '--master-addr=127.0.0.1','--master-port=29769',str(restore.__file__),'--manifest',str(restore_manifest)]
proof=LAB/'experiments/BF16CONTEXT32KBACKWARD2/parent_actual_full_model_hash_v1.json'
inventory=json.loads((LAB/'inventory/hardware.json').read_text())
uuids=[g['uuid'] for g in inventory['gpus'][:6]]
resource={'physical_gpu_indices':list(range(6)),'gpu_uuids':uuids,'cpu_threads':32,
    'host_ram_peak_gib_estimate':184,'host_ram_reserve_gib':16,'docker_slots':0,
    'per_gpu_peak_vram_gib_estimate_by_index':[27,27,23,23,23,27],
    'per_gpu_reserve_gib':.4,'disk_free_min_gib':100,'disk_output_quota_gib':4,
    'timeout_stop_seconds':90}
shared={'schema_version':1,'created_at_utc':now,'mode':'engineering_diagnostic_only',
    'canonical_matched_policy_qualified':False,'canonical_natural_parity_admitted':False,
    'contract':learner.CONTRACT,'runtime_contract':runtime,'factory':'qat_bf16_recomputed_policy_v25',
    'prepared_rollouts':link(prepared),'prepared_provenance':link(provenance),
    'genuine_K6':{'rollouts':6,'rewards':[1,1,0,1,1,1],'segments':130,'sampled_actions':44754,
        'maximum_combined_tokens':15951,'parallel_rounds':22,'rank_real_segment_counts':[22,22,22,22,21,21]},
    'CPU_tests_passed':5,'CPU_seconds':float(re.search(r'Ran 5 tests in ([0-9.]+)s',proc.stderr).group(1)),
    'CPU_stdout':link(stdout),'CPU_stderr':link(stderr),'CUDA_initialized':False,
    'actual_GPU_update_export_resume_verified':False,'optimizer_admission':False,
    'source_sha256':dict(sorted(pins.items())),
    'CPU_scope':['Exact frozen25 _update/backward(loss*6)/schedule/export/RNG helper code identity; meta1053keys220BF16trainables421norm410native',
        'Signed surrogate loss and all LoRA gradients match original CPU implementation exactly',
        'Real tiny BF16 export plus CPU AdamW step1/RNG/adapter restoration at LR1e-5; no six-rank or CUDA RNG claim',
        'Read-only actual130segments44754actions/rewards plus syntheticfinite .25drift raw-audit restore validation; false-pass/count tamper rejected',
        'Typed root decision/capacity fault guards; canonical type/source registry untouched'],
    'limitations':['Engineering objective uses actual behavior probabilities; current backend mismatch is recorded and does not imply canonical matched-policy training.',
        'Nativeforward/denseMarlin and localTorch norm VJPs are surrogate finiteprecision derivatives; no exactactor gradient claim.',
        'Actual factory25 fullmodel32768 BW20 and independent scoped new admission/audit/restore review remain required before the one step.',
        'Resume evaluates every action in the first consumed genuine fullsegment, with exact before/after scores; no all130segment resume score claim.']}
update_packet=learner.SOURCE_RECORD
write(update_packet,{**shared,'kind':'genuine_K6_engineering_update_v26_CPU_candidate',
    'entry':link(Path(learner.__file__)),'pending_command_argv':update_command,
    'admission_registry':str(learner.ADMISSIONS),'audit':'Durable exclusive six-rank raw44754score receipts before step, finiteonly acceptance, unchanged strict .02/.10 verdict, signed ratios/clamp±20/PPO clipping metrics.'})
restore_packet=LAB/'reports/k6_engineering_restore_only_v26_CPU_candidate.json'
write(restore_packet,{**shared,'kind':'k6_engineering_restore_only_v26_CPU_candidate',
    'entry':link(Path(restore.__file__)),'pending_command_argv':restore_command,
    'update_source_record':link(update_packet),'optimizer_steps':0,
    'restore_checks':'Original base/export/sixoptimizerstep1/CPU+CUDA RNG/adapter/exactfirstsegment score equality gates plus complete immutable rawengineering audit validation.'})
prereqs={name:{'path':None,'sha256':None} for name in ('tiled_cuda','resources','backward32k','engineering_decision','genuine_behavior_provenance')}
prereqs['genuine_behavior_provenance']=link(provenance)
registry={'kind':'genuine_K6_engineering_admissions_v26','admissions':{str(update_output):{
    'status':None,'run_id':'K6ENGINEERINGUPDATE26A','unit':'grpo-lab-k6engineeringupdate26a.service',
    'source_sha256':shared['source_sha256'],'runtime_contract':runtime,'prerequisites':prereqs,
    'independent_review':{'path':None,'sha256':None},'launcher_manifest_path':None,
    'launcher_manifest_sha256':None,'invocation_id':None}}}
review={'kind':'genuine_K6_engineering_update_v26_review','status':None,'source_sha256':shared['source_sha256'],
    'runtime_contract':runtime,'prerequisite_sha256':{k:v['sha256'] for k,v in prereqs.items()},
    'review_scope':'New isolated engineering admission/fullactionaudit/typedrestore difference; unchanged objective/export/restore reviews reused explicitly.'}
restore_manifest_template={'schema_version':1,'kind':'k6_engineering_restore_only_parent_manifest_v26',
    'id':'K6ENGINEERINGRESTOREONLY26','unit':'grpo-lab-k6engineeringrestoreonly26.service',
    'root_restore_evaluation_authorized':True,'optimizer_steps':0,'optimizer_admission':False,
    'mode':'engineering_diagnostic_only','canonical_matched_policy_qualified':False,
    'update_dir':str(update_output),'prepared_rollouts':str(prepared),'prepared_provenance':str(provenance),
    'checkpoint_full_hash_proof':str(proof),'source_sha256':shared['source_sha256'],
    'resource_request':{**resource,'artifact_root':str(restore_manifest.parent),'ports':[29769],'timeout_seconds':1500}}
root_template=LAB/'reports/genuine_K6_engineering26_root_binding_template_v1.json'
write(root_template,{'schema_version':1,'kind':'genuine_K6_engineering26_root_binding_template_v1','created_at_utc':now,
    'status':'CPUready_actualBW20_scopedreview_rootowner_admission_pending','created_registry_units_leases':False,
    'canonical_matched_policy_qualified':False,'optimizer_admission':False,'exact_source_sha256':shared['source_sha256'],
    'actual_runtime_contract':runtime,'update_source_record':link(update_packet),'restore_CPU_packet':link(restore_packet),
    'launch_command_prefix':['/usr/bin/env','--chdir='+str(ROOT)],
    'launch_env_required':['CUDA_DEVICE_ORDER=PCI_BUS_ID','CUDA_VISIBLE_DEVICES=0,1,2,3,4,5','QAT_LAB_GPU_LEASE=1',
        'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True','OMP_NUM_THREADS=5','MKL_NUM_THREADS=5'],
    'update_command_argv':update_command,'restore_command_argv':restore_command,
    'update_resource_request':{**resource,'artifact_root':str(update_output.parent),'ports':[29768],'timeout_seconds':4500},
    'restore_manifest_template':restore_manifest_template,'admission_registry_template':registry,'execution_review_template':review,
    'engineering_decision_template':{'kind':'genuine_K6_engineering_decision_v26','engineering_cycle_authorized':True,
        'finite_initial_mismatch_recorded_and_accepted':True,'canonical_matched_policy_qualified':False,'runtime_contract':runtime},
    'backward32k_certificate_template':{'kind':'genuine_K6_engineering_backward32k_prerequisite_v26','status':None,
        'actual_full_model_backward':False,'combined_tokens':32768,'ranks':list(range(6)),'optimizer_steps':0,
        'policy_factory':'qat_bf16_recomputed_policy_v25','raw_verified_readout':{'path':None,'sha256':None}},
    'required_steps':['Bind actual all6 factory25 BW20 and unchanged attention prerequisites; no canonical parity pass inserted.',
        'Scoped independent engineeringreview must match exact source/runtime/prerequisite hashes.',
        'Root create exact originalowner/resource/manifest/registry invocation; no CPUauthor GPU actions.',
        'One full44754 audit then unchangedoneAdamWstep/export/reload; preserve mismatchbooleans/rawreceipts.',
        'Root pin published export+state+six optimizer/RNG+six update reports+six rawinitialaudit receipts and update-source-record into new restore manifest.',
        'Zero-step all6 restore compares original export versus restored adapter/optimizer/RNG/fullfirstsegment scores exactly.']})
handoff=LAB/'reports/genuine_K6_engineering26_conditional_CPU_handoff_v1.json'
write(handoff,{'kind':'genuine_K6_engineering26_conditional_CPU_handoff_v1','created_at_utc':now,
    'update_CPU_packet':link(update_packet),'restore_CPU_packet':link(restore_packet),'runtime':link(runtime_path),
    'root_binding_template':link(root_template),'CPU_tests_passed':5,'CUDA_initialized':False,
    'canonical_matched_policy_qualified':False,'actual_cycle_complete':False,'optimizer_admission':False,
    'pending':['actual full32768 BW20 source-matching pass','independent scoped engineering review','root originalowner typedadmission','actual oneupdate/export then all6zero-step restore']})
print(json.dumps({'handoff':link(handoff),'update':link(update_packet),'restore':link(restore_packet),
    'runtime':link(runtime_path),'template':link(root_template),'source_pins':len(pins),'CPU_tests':5,'CUDA_initialized':torch.cuda.is_initialized()}))
