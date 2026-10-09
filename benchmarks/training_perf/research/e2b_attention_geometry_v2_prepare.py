"""Seal one new FP32 shared-KV reduction candidate against the retained proof."""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
ARITHMETIC='default_BF16_body_FP32_attention_sharedKV_reduction_FP32_head_stable_selected_VJP_v2'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def binding(path):return {'path':str(path),'sha256':sha(path)}
def write(path,value):
    with path.open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def main():
    os.sched_setaffinity(0,[36,37])
    files=[HERE/('e2b_attention_geometry_v2'+suffix) for suffix in ('.py','_readout.py','_prepare.py')]
    integration=HERE/'e2b_attention_candidate_v2_integration.py'
    for path in (*files,integration):ast.parse(path.read_text())
    # Exactly the two arithmetic statements differ; protect every other AST node.
    current=ast.parse((HERE/'e2b_attention_candidate_v1_integration.py').read_text())
    candidate=ast.parse(integration.read_text());current.body=current.body[1:];candidate.body=candidate.body[1:]
    replacements={'repeat_kv(key, module.num_key_value_groups).float()':'repeat_kv(key.float(), module.num_key_value_groups)',
        'repeat_kv(value, module.num_key_value_groups).float()':'repeat_kv(value.float(), module.num_key_value_groups)'}
    original=(HERE/'e2b_attention_candidate_v1_integration.py').read_text()
    for old,new in replacements.items():assert original.count(old)==1;original=original.replace(old,new)
    rewritten=ast.parse(original);rewritten.body=rewritten.body[1:]
    assert ast.dump(candidate)==ast.dump(rewritten)
    old_job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_attention_geometry_v1_gpu2'
    old_record=old_job/'worker/attention-geometry.json';record=json.loads(old_record.read_text())
    assert record['status']=='geometry_components_assessed'
    old_plan=HERE/'e2b_attention_geometry_v1_plan.json';policy=json.loads(old_plan.read_text())
    prior={'job':str(old_job),'record':binding(old_record),'reference':binding(Path(record['reference'])),
        'outputs':binding(Path(record['outputs'])),'plan':binding(old_plan),'receipt':binding(old_job/'receipt.json')}
    assert prior['reference']['sha256']==record['reference_sha256'] and prior['outputs']['sha256']==record['outputs_sha256']
    sources={str(path):sha(path) for path in (*files,integration)}
    sources.update(policy['source_sha256'])
    for key in ('record','reference','outputs','plan','receipt'):sources[prior[key]['path']]=prior[key]['sha256']
    for suffix in ('job.json','launch.json'):sources[str(old_job/suffix)]=sha(old_job/suffix)
    sources[str(HERE/'e2b_attention_candidate_v1_readout.py')]=sha(HERE/'e2b_attention_candidate_v1_readout.py')
    # Source-only CPU gate. References and both retained baselines are reused.
    plan={'schema':'e2b_attention_geometry_predeclared_plan_v2','prepared_before_new_candidate_GPU_assessment':True,
        'source_sha256':sources,'arithmetic_mode':ARITHMETIC,'torch_git_version':policy['torch_git_version'],
        'prior':prior,'geometries':policy['geometries'],'precision_flags':policy['precision_flags'],
        'original_strict_policy_retained':policy['original_strict_policy_retained'],
        'cancellation_aware_policy':policy['cancellation_aware_policy'],
        'new_candidate':'Only cast K/V to FP32 BEFORE repeat_kv; shared-head VJP sums FP32 before one BF16 leaf cast. Q/mask/QK/softmax/AV/output cast/head/body unchanged.',
        'comparison':'New candidate against identical saved Q16/K16/V16/gO16/mask16/FP64 refs. Retained native and old FP32 outputs/failed gates reused unchanged; neither baseline re-executed.',
        'decision':'All Y/gQ/gK/gV must satisfy unchanged aware element AND row budgets in both synthetic geometries; every strict/aware failure retained. Independent CPU reference reader required before adopting new identity.',
        'synthetic_not_captured':True,'wholecycle_admission':False,'training_quality':'UNMEASURED',
        'mask_scale_GQA_contract':'Original additive BF16 mask, Q global560:624,K0:624, local512/globalfullcausal,GQA8,scale1,dropout0,no attention softcap.',
        'limits':{'outer_seconds':60,'inner_seconds':50,'CPU_threads':4,'RAM_GiB':8,'GPU_MiB':4096,'GPU6_excluded':True}}
    target=HERE/'e2b_attention_geometry_v2_plan.json';write(target,plan)
    label='e2b_attention_geometry_v2_gpu2'
    manifest={'label':label,'kind':'diagnostic','gpus':[2],'cpu_threads':4,'worker_threads':4,
        'max_ram_gib':8,'max_gpu_memory_mib':{'2':4096},'timeout_seconds':60,
        'command':[str(ROOT/'benchmarks/.venv/bin/python'),str(files[0]),'--plan',str(target),'--output','{output}'],
        'source_sha256':{**sources,str(target):sha(target)},
        'decision':'One cast-before-repeat attention FW/VJP candidate only; reuse same predeclared V1 operands/references and old native/FP32 outputs. No model/actor/fulltraining; original tolerances/failures immutable.'}
    sys.path.insert(0,str(HERE.parent));from gpu_queue import validate
    validate(manifest);assert not (ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/label).exists()
    path=HERE/'e2b_attention_geometry_v2_manifest.json';write(path,manifest)
    assert 'torch' not in sys.modules
    write(HERE/'e2b_attention_geometry_v2_preparation.json',{'status':'QUEUE_READY_SOURCE_REVIEW',
        'manifest':str(path),'manifest_sha256':sha(path),'plan_sha256':sha(target),'arithmetic_mode':ARITHMETIC,
        'source_pins':len(manifest['source_sha256']),'two_statement_AST_only_change_verified':True,
        'CPU_affinity':sorted(os.sched_getaffinity(0)),'Torch_imported':False,'GPU_jobs_launched':0,
        'independent_reader':str(files[1]),'runtime_and_accuracy':'UNMEASURED_FOR_NEW_CANDIDATE'})
    print(json.dumps({'manifest':str(path),'sha256':sha(path),'plan_sha256':sha(target),'source_pins':len(manifest['source_sha256'])}))


if __name__=='__main__':main()
