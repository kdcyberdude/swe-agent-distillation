"""Prepare only immutable source/operand metadata; no actor or authority."""
import copy
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREFIX='e2b-grpo-original-K6-native-M2-prep-resume-20261011-'
ROOT=HERE.parents[2]
OLD=HERE/'e2b-grpo-private-expand-actor-resume-20261011-preparation-v1.json'
OLD_SHA='8df8ac647cee769695cd395d5dd5fb31bac0792e975d91d5af6b8dc2a487b4dc'


def pin(path):
    raw=path.read_bytes()
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def build():
    raw=OLD.read_bytes();assert hashlib.sha256(raw).hexdigest()==OLD_SHA
    prior=json.loads(raw);ops=json.loads((HERE/(PREFIX+'operands-v1.json')).read_bytes())
    source=copy.deepcopy(prior['source_sha256'])
    named=[OLD,HERE/'e2b-grpo-private-expand-actor-resume-20261011-worker-v1.py',
        HERE/'e2b-grpo-private-expand-root-assembly-resume-20261011-assemble-v1.py',
        ROOT/'models/gemma-4-E2B-it/config.json']
    named += [HERE/(PREFIX+s) for s in ('provider-v1.py','runtime-v1.py','controller-v1.py','worker-v1.py',
        'assemble-v1.py','prepare-v1.py','proof-v1.py','operands-v1.json','cost-v1.json','guide-v1.md')]
    base=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
    named += [base/s for s in ('v1/kv_cache_interface.py','v1/core/kv_cache_utils.py','v1/core/sched/scheduler.py',
        'v1/worker/gpu_input_batch.py','v1/sample/sampler.py','v1/sample/ops/topk_topp_sampler.py')]
    for row in ops['records']:
        for ref in row['retained_sources'].values():source[ref['path']]=ref['sha256']
    for path in named:source[str(path)]=pin(path)['sha256']
    budget=dict(CPU_threads=3,actor_threads=2,parent_threads=1,RAM_GiB=50,GPU_added_MiB=30000,worker_seconds=230,
        external_seconds=240,actor_ready_seconds=90,request_timeout_seconds=60,cleanup_reserve_seconds=10)
    template=copy.deepcopy(prior['root_plan_skeleton'])
    template.update(schema='e2b_original_K6_native_M2_plan_v1',arms=['native_M2'],budget=budget,graph_configuration=None,
        native_M2_operands=pin(HERE/(PREFIX+'operands-v1.json')),adapter_directory='/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/e2b_actor_density_v1_adapter')
    for key,name in [('retained_HTTP_request','http'),('retained_tokenize','tokenize')]:
        template[key]={k:v for k,v in ops['records'][0]['retained_sources'][name].items() if k in ('path','sha256')}
    proposal=copy.deepcopy(prior['queue_proposal'])
    proposal.update(label='e2b_grpo_original_K6_native_M2_eager_screen_resume_20261011_gpu0_v1',worker_threads=1,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/(PREFIX+'worker-v1.py')),'--run','--plan',
            str(HERE/'e2b-grpo-original-K6-native-M2-root-resume-20261011-plan-v1.json'),'--plan-sha','<root exact SHA>','--output','{output}'])
    return dict(schema='e2b_original_K6_native_M2_source_preparation_v1',default_off=True,dispatch_allowed=False,
        source_sha256=source,source_count=len(source),retained_original_packet=prior['retained_original_packet'],
        retained_graph_plan={k:template[k] for k in ('actual_eight_request_readout','retained_HTTP_request','retained_tokenize')},
        current_root_authority_skeleton=prior['current_root_authority_skeleton'],root_plan_skeleton=template,queue_proposal=proposal,
        operands=template['native_M2_operands'],original_actor_preparation=pin(OLD),
        original_config=pin(ROOT/'models/gemma-4-E2B-it/config.json'),
        KV_geometry=dict(layers=35,own_KV_layers=15,shared_alias_layers=20,own_sliding_layers=12,own_full_layers=3,
            KV_heads=1,BF16_bytes=2,sliding_head_dim=256,full_head_dim=512,sliding_window=512,
            context_cap=32768,batch_prefill_tokens=4096,max_num_seqs=6,
            conditional_unpadded_block32_per_request_bytes=258342912,
            hybrid_disabled_unpadded_full_context_per_request_bytes=603979776,
            actual_group_padding_pool_freecapacity_and_M2_fit='Unknown until bounded runtime screen; not a fabricated prerequisite'),
        root_assembly_template=dict(entry=str(HERE/(PREFIX+'assemble-v1.py')),
            decision_schema='e2b_original_K6_native_M2_root_assembly_decision_v1',
            decision_required=['root_authorized_once','assembly_script','source_preparation','independent_actor_review',
                'independent_assembly_review','outputs','cost','fresh_dispatch'],
            dispatch_schema='e2b_private_expand_fresh_root_dispatch_v1',
            reused_model_adapter_identity='e2b-grpo-root-currentboot-identity-resume-20261011-result-v1.json',
            reused_interpreter_identity='e2b-grpo-root-currentboot-interpreter-resume-20261011-result-v1.json',
            fresh_queue_owner_proc_compute_UUID_port_stat_age_gate='Unchanged original pure construct'),
        holds=['Independent source/assembly review and actual root fresh authority/lease admission',
            'Actual M2 row1/native neutral q/RNG/commits and natural terminal cleanup',
            'Actual runtime KV group/padding and fit; full32768 M2 remains unknown',
            'Serial-vs-M2 arithmetic/density cohort, all-six real rollouts/reward/genuine learner and quality',
            'All performance claims: inherited full-vocabulary host hashes and synchronizations are diagnostic observer overhead'],
        production_kernel_changed=False,B1_fusion_installed=False,whole_cycle=False,quality_qualified=False,performance_qualified=False)


if __name__=='__main__':
    path=HERE/(PREFIX+'preparation-v1.json')
    with path.open('x') as stream:json.dump(build(),stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\n')
