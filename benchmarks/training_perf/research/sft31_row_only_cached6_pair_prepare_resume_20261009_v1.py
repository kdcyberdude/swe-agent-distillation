"""CPU-only source/state reuse and a held original-six-update loader pair."""
import ast
import copy
from datetime import datetime,timezone
import inspect
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import sft31_row_only_cached6_pair_rank_resume_20261009_v1 as rank
from sft31_row_only_cached6_pair_rank_resume_20261009_v1 import HERE,ROOT,PREP,AP,read,write,sha,require


def original_state_proof():
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/sft31_row_only_full_init_resume_20261009_v1'
    launch,receipt,manifest,result=[read(job/n) for n in ('launch.json','receipt.json','job.json','worker/result.json')]
    require(receipt['exit_code']==0 and receipt['timed_out'] is False and not receipt.get('resource_violation')
            and receipt['gpus']==launch['gpus']==list(range(6)),'Actual earned full-state initialization completion')
    require(sha(job/'job.json')==launch['job_sha256'] and manifest['source_sha256']==launch['source_sha256'],'Actual immutable initializer source closure')
    for path,digest in launch['source_sha256'].items():
        require(sha(path)==sha(job/'sources'/digest)==digest,'Unchanged earned initializer source/archive')
    require(result['status']=='FULL_ROW_ONLY_LOADER_STATE_EXACT_PAIR_CAPTURED' and result['owner_unchanged'] is True
            and result['forward_calls']==0 and result['page_cache_or_repeatability_controlled'] is False,'Prior diagnostic remains initialization-only')
    evidence={str(job/n):sha(job/n) for n in ('job.json','launch.json','receipt.json','worker/result.json')}
    for r in range(6):
        a,b=[read(job/f'worker/{mode}/rank{r}.result.json') for mode in ('control','candidate')]
        require(a['state_proof']==b['state_proof'] and a['state_proof']['managed_frozen_projection_count']==410
                and a['state_proof']['LoRA_matrix_count']==220 and a['LoRA_seed']==b['LoRA_seed']==7
                and a['owner_unchanged'] is b['owner_unchanged'] is True and a['forward_calls']==b['forward_calls']==0,
                'All six full-factory parameter/buffer/alias/seed state exact without ignored owners')
        for mode in ('control','candidate'):
            path=job/f'worker/{mode}/rank{r}.result.json';evidence[str(path)]=sha(path)
    return {'job':str(job),'result_sha256':sha(job/'worker/result.json'),'all_six_state_and_aliases_exact':True,
            'LoRA_seed':7,'managed_frozen_projections':410,'forward_calls':0,
            'max_control_init_seconds':result['max_control_init_seconds'],'max_candidate_init_seconds':result['max_candidate_init_seconds'],
            'prior_order':['control','candidate'],'prior_page_cache_or_repeatability_controlled':False,
            'scope':'Reused earned arithmetic-preserving initializer state only. Prior startup timing is diagnostic; no training or physics qualification.'},evidence


def admission_checks(prep):
    plan=copy.deepcopy(prep);review={'path':'synthetic-cached6-root-review','sha256':'b'*64}
    plan.update(default_off=False,dispatch_allowed=True,root_source_admission=review)
    plan['source_sha256']={**prep['source_sha256'],str(PREP):'a'*64,review['path']:'b'*64}
    old_read,old_sha=rank.read,rank.sha
    rank.read=lambda p:prep if Path(p)==PREP else plan
    rank.sha=lambda p:plan['source_sha256'][str(p)]
    try:
        require(rank.admission(AP)==plan,'Positive initializer-only admission')
        rejections=[]
        for name,change in (
            ('default_off',lambda p:p.update(default_off=True)),
            ('eight_updates',lambda p:p['endpoint_updates'].update(candidate=8)),
            ('candidate_reseed',lambda p:p['worker_arguments_by_arm']['candidate'].extend(['--seed','9'])),
            ('relaxed_quality',lambda p:p['original_quality_policy'].update(margin_nats_per_token=.1)),
            ('changed_gpu_allocation',lambda p:p['GPU_UUIDs'].pop()),
            ('missing_source_overlay',lambda p:p['source_sha256'].pop(review['path'])),
            ('extra_key',lambda p:p.update(unreviewed=True))):
            saved=copy.deepcopy(plan);change(plan)
            try:rank.admission(AP)
            except (ValueError,KeyError):rejections.append(name)
            else:raise ValueError('Missing required negative rejection: '+name)
            plan.clear();plan.update(saved)
        return rejections
    finally:rank.read,rank.sha=old_read,old_sha


def main():
    require(sorted(os.sched_getaffinity(0))==[46],'CPU46 source-only allocation');began=time.monotonic()
    prior=rank.load_prior();old=read(HERE/'sft31-time-to-equivalent-quality-resume-20261008-preparation-v1.json')
    require(old['endpoint_updates']['control']==6 and old['original_quality_policy']['margin_nats_per_token']==.01,'Original cached6 objective and quality policy')
    argv=old['worker_arguments_by_arm']['control'];require(argv[argv.index('--repeats')+1]=='6' and '--trajectory' in argv
         and '--export-adapters' in argv and '--profile' not in argv and '--capture-attention' not in argv,'Original complete six-update cohort')
    source=Path(old['selected_worker_snapshot']).read_text();require(sha(old['selected_worker_snapshot'])==old['selected_worker_sha256'],'Frozen original selected source')
    candidate=rank.initializer_only_source(source);wrapper=rank.route_main_source(inspect.getsource(prior.main))
    import sft31_row_first_loader_facade_resume_20261009_v1 as loader
    initializer=loader.initializer_source(loader.ORIGINAL.read_text())
    require(candidate.replace(rank.AFTER,rank.BEFORE,1)==source and 'ignored_params' not in candidate.replace(source,'')
            and '--repeats' not in rank.AFTER,'Initializer-only complete source inverse')
    require('torch' not in sys.modules,'Source proof must not import a GPU framework')
    state,evidence=original_state_proof()
    control_job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/sft31_equivalent_quality_selected6_resume_20261008_v1'
    control_receipt=read(control_job/'receipt.json');require(control_receipt['exit_code']==0,'Earned matching cached6 cost receipt')
    retained=sum(p.stat().st_size for p in (control_job/'worker').rglob('*') if p.is_file())
    source_inventory=read(HERE/'sft31-time-to-equivalent-quality-resume-20261008-selected6manifest-v1.json')['source_sha256']
    # This control route imports the old wrapper's code but never its retain-arm
    # hot-cache/host-layout gates. Their raw numerical fixtures are unnecessary.
    sources={p:d for p,d in source_inventory.items() if Path(p).suffix in ('.py','.so','.cubin') or Path(p).name=='METADATA'}
    sources.update(read(HERE/'sft31-row-only-full-init-resume-20261009-preparation-v1.json')['source_sha256'])
    sources.update(evidence)
    for path in (Path(__file__).resolve(),Path(rank.__file__).resolve(),HERE/'sft31_row_only_cached6_pair_controller_resume_20261009_v1.py',
                 HERE/'sft31_time_to_equivalent_quality_resume_20261008_worker_v1.py',HERE/'pm_sft_controller_v1.py',HERE/'e2b_sft_critical_path_profile_lease_resume_20261008.py',
                 old['selected_worker_snapshot'],old['original_quality_policy']['fixture'],old['worker_arguments_by_arm']['control'][argv.index('--inputs')+1],
                 control_job/'receipt.json',control_job/'worker/quality.json',HERE/'sft31-time-to-equivalent-quality-resume-20261008-readout-result-v1.json'):
        sources[str(path)]=sha(path)
    for part in old['historical_selected6_reference'].values():sources[part['path']]=part['sha256']
    for path,digest in sources.items():require(Path(path).stat().st_size<=64*2**20 and sha(path)==digest,'Bounded actual frozen imported-source inventory')
    prep={'schema':'held_original_cached6_row_only_initializer_matched_whole_job_pair_v1','prepared_utc':datetime.now(timezone.utc).isoformat(),
          'default_off':True,'dispatch_allowed':False,'source_sha256':sources,'job_label':'sft31_row_only_cached6_matched_pair_resume_20261009_v1',
          'GPU_UUIDs':old['GPU_UUIDs'],'selected_worker_snapshot':old['selected_worker_snapshot'],'selected_worker_sha256':old['selected_worker_sha256'],
          'worker_arguments_by_arm':{'control':argv,'candidate':list(argv)},'endpoint_updates':{'control':6,'candidate':6},
          'checkpoint_identity':old['checkpoint_identity'],'budget':old['budget'],'original_quality_policy':old['original_quality_policy'],
          'historical_selected6_reference':old['historical_selected6_reference'],'earned_initializer_state_proof':state,
          'source_inverse':{'original_training_source_SHA256':sha(old['selected_worker_snapshot']),
                            'candidate_training_source_SHA256':__import__('hashlib').sha256(candidate.encode()).hexdigest(),
                            'old_control_wrapper_source_SHA256':__import__('hashlib').sha256(inspect.getsource(prior.main).encode()).hexdigest(),
                            'initializer_only_wrapper_source_SHA256':__import__('hashlib').sha256(wrapper.encode()).hexdigest(),
                            'row_only_initializer_source_SHA256':__import__('hashlib').sha256(initializer.encode()).hexdigest()},
          'pair_resource_envelope':{'CPU_threads':24,'math_threads':4,'host_RAM_GiB':208,'all_physical_GPUs':[0,1,2,3,4,5],
                                   'per_rank_worker_seconds':1200,'per_child_torchrun_seconds':1230,'checkpoint_conditioning_seconds_each':60,
                                   'pair_controller_seconds':2620,'queue_seconds':2700,'retained_worker_bytes':2*2**30,
                                   'GPU_caps_MiB':old['budget']['GPU_memory_MiB'],'GPU6_excluded':True},
          'cache_and_order_control':{'order':['candidate','control'],'same_immutable_checkpoint_fully_resident_before_each_child':True,
                                    'residency_method':'Read-only mincore before/after a bounded8MiB-buffer sequential file-specific warm read; abort before child if any page missing.',
                                    'global_cache_drop':False,'preparation_scope':'Separate checkpoint-conditioning time; no whole-job cold-storage claim.',
                                    'qualification_limit':'Single matched warm-cache pair; thermal/time drift remains observed scheduling uncertainty, not repeated/counterbalanced confidence.'},
          'cost_decision':{'decision':'Measure whole-job time and six-board energy with unchanged six-update source/objective/quality after an arithmetic-preserving loader-only integration.',
                           'why_cheaper_evidence_insufficient':'The already exact full-state initialization proof is reused. Its control-first startup comparison had a cache-order confound and no forward/training/quality or whole-job scope. A fresh matching cached6 pair is needed to measure retained startup savings in an entire qualified job.',
                           'prior_original_cached6_queue_seconds':control_receipt['wall_seconds'],'prior_original_cached6_retained_bytes':retained,
                           'maximum_children':2,'maximum_original_updates':12,'maximum_original_warmups':2,
                           'no_eight_update_arm':True,'prior_838s_is_cost_only_not_new_timing_baseline':True},
          'qualification_gates':{'source':'Entire original selected training source inverse differs only at the frozen initializer route. Original410 FSDP owners and native forward/backward/cache/objective preserved.',
                                 'numerical':'Reuse the exact all6 full initializer state proof. Original losses/gradients/Adam/exports retained; exact hashes remain diagnostics. No unrelated ignored-owner candidate gate is required.',
                                 'quality':'Both initial/final44-task23repo NLLs newly scored by the unchanged original scorer. Fresh control must pass frozen historical selected6 original95/.01; candidate must pass fresh control and historical selected6 original95/.01.10Kdraws/seed7. Heldout never trains. CPU readout before promotion.',
                                 'performance':'Fresh control vs candidate same6 updates/warm-cache/hardware/leases/source. Loop, whole child, outer pair and board-energy scopes separate. Candidate timing stays provisional until original quality gate passes.',
                                 'broader_quality':'Not established by this pilot; no multi-seed, repair quality, minimum first crossing or physics-ceiling claim.'},
          'ownership':'One performance queue lease reserves all GPUs0–5 across BOTH children and conditioning. Canonical inherited OFDs passed only to each direct torchrun; rank verifies its live direct ancestor and actual outer queue source. Foreign service leases are respected; no interruption or chat telemetry.',
          'root_binding':'Only flags/source map change; add root_source_admission; AP source overlay prepPIN+reviewPIN. Manifest closure=APsources+APpin. All sources<=64MiB; no raw655MB unrelated operation fixture copied.',
          'training_quality_qualified':False,'performance_promotion':False,'physics_limit':False}
    rejected=admission_checks(prep)
    cli={}
    for path in (Path(rank.__file__),HERE/'sft31_row_only_cached6_pair_controller_resume_20261009_v1.py'):
        result=subprocess.run([sys.executable,str(path)],check=True,capture_output=True,text=True,timeout=10)
        cli[path.name]=json.loads(result.stdout);require(cli[path.name]=={'default_off':True,'framework_imports':0,'GPU_calls':0},'Actual default-off child/controller CLI')
    from sft31_row_only_cached6_pair_controller_resume_20261009_v1 import file_residency
    require(file_residency(Path(__file__))['all_pages_resident'],'Actual read-only mincore on tiny source fixture; model file never touched')
    proof={'schema':'row_only_cached6_initializer_only_source_proof_v1','status':'SOURCE_INVERSES_EARNED_STATE_REUSE_AND_DEFAULT_OFF_CONTRACT_PASS',
           'source_inverses':prep['source_inverse'],'full_state_proof_reused':state,'positive_admission':True,'negative_rejections':rejected,
           'default_off_actual_CLI':cli,'source_pins':len(sources),'source_archive_total_unique_bytes':sum(Path(p).stat().st_size for p in {d:p for p,d in sources.items()}.values()),
           'source_scope':'No previous ignored-owner or mapped8 numerical gate is adopted. Their importable code stays frozen; unused raw numerical fixtures are excluded.',
           'resources':{'CPU_affinity':sorted(os.sched_getaffinity(0)),'math_threads':1,'wall_seconds':time.monotonic()-began,
                        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'framework_imports':int('torch' in sys.modules),
                        'GPU_calls':0,'training_calls':0,'model_file_reads':0}}
    require(proof['resources']['wall_seconds']<=180 and proof['resources']['peak_RSS_bytes']<=2**30 and 'torch' not in sys.modules,'Actual bounded source preparation')
    proof_path=HERE/'sft31-row-only-cached6-pair-resume-20261009-source-proof-v1.json';write(proof_path,proof)
    prep['source_sha256'][str(proof_path)]=sha(proof_path);write(PREP,prep)
    mf=HERE/'sft31-row-only-cached6-pair-resume-20261009-manifest-preparation-v1.json'
    manifest={'label':prep['job_label'],'kind':'performance','gpus':list(range(6)),
              'command':[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/'sft31_row_only_cached6_pair_controller_resume_20261009_v1.py'),
                         '--run','--plan',str(AP),'--output','{output}'],
              'cpu_threads':24,'worker_threads':4,'max_ram_gib':208,'max_gpu_memory_mib':old['budget']['GPU_memory_MiB'],
              'timeout_seconds':2700,'default_off':True,'dispatch_allowed':False,'diagnostic_timing':False,
              'environment':{},'decision':prep['cost_decision']['decision'],'hold_reason':'Root source/resource admission; full-six exclusive lease must wait for partial GRPO owners.',
              'source_sha256':{**prep['source_sha256'],str(PREP):sha(PREP)}}
    write(mf,manifest)
    guide={'preparation':{'path':str(PREP),'sha256':sha(PREP)},'manifest':{'path':str(mf),'sha256':sha(mf)},
           'source_proof':{'path':str(proof_path),'sha256':sha(proof_path)},'source_pins':len(sources)+1,
           'resource_envelope':prep['pair_resource_envelope'],'new_comparable_cohort':'Fresh warm-checkpoint original cached6, both six updates. Historical838s used for cost only; no percentages against incompatible cold/order-uncontrolled jobs.',
           'root_admission':'Generic<=64MiB helper can overlay prep+rootreview pins; all protected prep fields immutable. MF source closure admittedAPsources+APpin; flagsfalse/true and hold_reasonnull. Check owners/leases; do not disturb partial GRPO or running sources.',
           'next_CPU_readout':'Bind both actual child/outer receipts/source archives; verify original6 schedule/state/exports/initial-NLL and the unchanged fresh+historical original95/.01 quality gate before any best promotion.'}
    guide_path=HERE/'sft31-row-only-cached6-pair-resume-20261009-root-admission-guide-v1.json';write(guide_path,guide)
    print(json.dumps(guide))


if __name__=='__main__':main()
