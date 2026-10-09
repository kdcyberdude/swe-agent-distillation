"""Held six-update resource/source packet; no numerical/model/data proof repeated."""
import ast
import copy
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STEM = 'sft31-native-packed-backward-resume-20261008-host-layout-six-update-'
read = lambda p: json.loads(Path(p).read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
ref = lambda p: {'path':str(Path(p).absolute()),'sha256':sha(p)}


def write(path, value):
    with path.open('x') as stream:
        json.dump(value,stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\n')


def module(path, name):
    spec = importlib.util.spec_from_file_location(name,path)
    value = importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value


def main():
    assert sorted(os.sched_getaffinity(0))==[47] and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    resource.setrlimit(resource.RLIMIT_AS,(128*2**20,128*2**20));signal.alarm(55)
    began=time.monotonic()
    oldpath=HERE/'sft31-native-packed-backward-resume-20261008-host-layout-training-preparation-v3.json'
    old=read(oldpath)
    currentpath=HERE/'sft31-native-packed-backward-resume-20261008-host-layout-training-readout-result-v3.json'
    current=read(currentpath)
    assert current['status']=='ONE_COMPLETE_UPDATE_PAIR_ASSESSED' and current['hot7_all_rank_cache_ledger_verified'] is True and current['automatic_promotion'] is False
    workerpath=HERE/(STEM+'worker-v1.py');readerpath=HERE/(STEM+'readout-v2.py')
    worker=module(workerpath,'_held_host_layout_six_worker')
    reader=module(readerpath,'_held_host_layout_six_reader')
    worker.prepared();reader.prepared()
    checks=['exact_original_worker_admission_main_and_lease_source_inverse','exact_original_reader_admission_pair_state_source_inverse']
    original=(HERE/'sft31-native-packed-backward-resume-20261008-host-layout-training-worker-v3.py').read_text()
    oldtree,newtree=ast.parse(original),ast.parse(workerpath.read_text())
    for name in ('routed','require_hot_operation','layout_validation_closure','require_layout_data_gate'):
        extract=lambda tree,text:ast.get_source_segment(text,next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name))
        assert extract(oldtree,original)==extract(newtree,workerpath.read_text())
    checks.append('original_source_routing_hot7_data_and_operation_gates_byte_unchanged')
    instrumented=worker.instrument_source(Path(old['selected_worker_snapshot']).read_text())
    assert instrumented.count('with _quality_native_cache_context():')==1 and instrumented.count('_packed_update_clear()')==1
    ast.parse(instrumented);checks.append('only_existing_backward_clear_and_original_NLL_cache_scope_source_seams')
    scope=next(n for n in ast.walk(newtree) if isinstance(n,ast.FunctionDef) and n.name=='quality_scope')
    def fixture(steps,events,fail=False,occupied=False):
        native=SimpleNamespace(_GPU_CACHE={0:1} if occupied else {},_CPU_CACHE={},_CPU_INPUT_LAYOUT_CACHE={},_CPU_INPUT_LAYOUT_LAYER=None,_METRICS={'GPU_peak_layer_bytes':123})
        norms=SimpleNamespace()
        def clear():
            native._GPU_CACHE.clear();native._CPU_CACHE.clear();native._CPU_INPUT_LAYOUT_CACHE.clear();native._CPU_INPUT_LAYOUT_LAYER=None;native._METRICS['GPU_peak_layer_bytes']=0
        original_methods=(lambda:None,lambda:None,lambda:None,clear,lambda:None)
        active_methods=(lambda:None,lambda:None,lambda:None,clear,lambda:None)
        native._cpu_input_layout,native._native_prepared,native.cache_readout,native.clear_native_marlin_caches,norms.clear_native_marlin_gpu_cache=active_methods
        namespace={'contextmanager':contextmanager,'prior':worker.prior,'native':native,'norms':norms,'stats':{'explicit_update_clears':steps},'quality_events':events,'native_peak':[0],'original_quality_methods':original_methods}
        exec(compile(ast.unparse(scope),str(workerpath)+':actual-source-quality-scope-fixture','exec'),namespace)
        with namespace['quality_scope']():
            assert (native._cpu_input_layout,native._native_prepared,native.cache_readout,native.clear_native_marlin_caches,norms.clear_native_marlin_gpu_cache)==original_methods
            if fail: raise RuntimeError('synthetic scoring exception')
        assert (native._cpu_input_layout,native._native_prepared,native.cache_readout,native.clear_native_marlin_caches,norms.clear_native_marlin_gpu_cache)==active_methods
    events=[];fixture(1,events);fixture(7,events)
    assert len(events)==2 and all(e['training_cache_methods_restored'] and e['all_caches_empty_after_scoring'] for e in events)
    checks.append('actual_source_original_cache_methods_scoring_and_strict_restoration_fixture')
    for steps,ev,occupied in ((0,[],False),(1,[],True),(7,[],False)):
        try:fixture(steps,ev,occupied=occupied)
        except ValueError:pass
        else:raise ValueError('Invalid scoring boundary accepted')
    checks.append('occupied_or_wrong_or_missing_initial_scoring_boundary_rejected')
    exception_events=[]
    try:fixture(1,exception_events,fail=True)
    except RuntimeError:pass
    else:raise ValueError('Scoring exception not propagated')
    assert exception_events[0]['training_cache_methods_restored'] and exception_events[0]['all_caches_empty_after_scoring']
    checks.append('scoring_exception_propagates_after_actual_source_cleanup_fixture')
    jobs=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'
    historical=jobs/'sft31_six_varying_quality_cached_v1_r6'
    historical_result=read(historical/'worker/result.json');historical_quality=read(historical/'worker/quality.json')
    historical_manifest=read(historical/'job.json')
    identity_fields=('torch','transformers','model','precision','model_config_sha256','checkpoint_header_sha256',
        'checkpoint_bytes','lora_rank','lora_alpha','uuids','attention','activation_storage','softmax','assignment',
        'native_prepared_cache','native_host_input_cache','checkpoint_cache')
    initial_sha=[v['initial_adapter_sha256'] for v in historical_result['per_rank']]
    for arm in current['arms'].values():
        assert all(arm['result'][key]==historical_result[key] for key in identity_fields)
        assert [v['initial_adapter_sha256'] for v in arm['result']['per_rank']]==initial_sha
    assert historical_manifest['source_sha256'][str(ROOT/'benchmarks/training_perf/sft.py')]==old['selected_worker_sha256']
    numerical_sources={path:digest for path,digest in historical_manifest['source_sha256'].items()
        if 'grpo_workstation_lab/adapters/' in path or Path(path).name in ('sft_quality_nll_v1.py','resum_training.py','policy.py','training_state.py','varying_input.py')}
    assert all(old['source_sha256'].get(path)==digest and sha(path)==digest for path,digest in numerical_sources.items())
    initial_proof=HERE/(STEM+'initial-reference-proof-v1.json')
    reference_metadata={key:ref(historical/path) for key,path in {'job':'job.json','receipt':'receipt.json','result':'worker/result.json','quality':'worker/quality.json'}.items()}
    write(initial_proof,{'schema':'original_initial_NLL_represented_state_source_identity_proof_v1','status':'PASS',
        'actual_reference_metadata':reference_metadata,'current_strict_actual_pair':ref(currentpath),
        'all6_actual_initial_adapter_SHA256':initial_sha,'identical_actual_runtime_checkpoint_math_fields':{key:historical_result[key] for key in identity_fields},
        'original_numerical_source_SHA256':numerical_sources,'original_SFT_snapshot_SHA256':old['selected_worker_sha256'],
        'heldout_fixture_SHA256':historical_quality['initial']['inputs_sha256'],
        'future_actual_reuse_guards':['Same actual local initial adapter digest before inheritance','Empty original Adam state and all gradients None',
            'Same actual Torch/Transformers and original math flags','Exact original represented evaluation tokens/masks and real/padding rank assignment',
            'Original state_digest before/after and CPU/CUDA/Python RNG unchanged','Exact original inherited records/aggregate independently verified by final reader'],
        'stochastic_forward_contract':'Original source policy.eval/no_grad/native teacher scorer with config.use_cache=False; no new model forward during initial reference inheritance.',
        'checkpoint_scope':'Same original checkpoint header/size/math identity and immutable current producer/full-checkpoint evidence; no new23GB rehash or historical fullhash invented.',
        'new_initial_or_final_NLL_computed':False,'same_loss_inference_used':False,'GPU_Docker_framework_calls':0})
    checks.append('all6_original_initial_representation_numerical_source_and_runtime_identity_for_reference_reuse')
    initial_eval_seconds=max(v['energy']['seconds'] for v in historical_quality['initial']['per_rank'])
    eval_seconds=max(v['energy']['seconds'] for v in historical_quality['update6']['per_rank'])
    setup=max(max(v['setup_energy']['seconds'] for v in arm['result']['per_rank']) for arm in current['arms'].values())
    warmup=max(max(v['rows'][0]['step_seconds'] for v in arm['result']['per_rank']) for arm in current['arms'].values())
    residual=max(arm['receipt']['wall_seconds']-max(v['setup_energy']['seconds'] for v in arm['result']['per_rank'])-max(v['rows'][0]['step_seconds'] for v in arm['result']['per_rank'])-arm['result']['measured_loop']['seconds'] for arm in current['arms'].values())
    conservative=setup+warmup+historical_result['measured_loop']['seconds']+eval_seconds+residual
    costpath=HERE/(STEM+'cost-decision-v1.json')
    write(costpath,{'schema':'held_original_six_update_layout_cost_quality_decision_v1','default_off':True,'dispatch_allowed':False,
        'actual_one_update_readout':ref(currentpath),'original_complete_six_NLL_metadata':{k:ref(historical/k) for k in ('receipt.json','worker/result.json','worker/quality.json')},
        'actual_stage_basis_seconds':{'current_max_setup':setup,'current_max_warmup':warmup,'original_actual_changing_six_loop':historical_result['measured_loop']['seconds'],'original_fresh_final_NLL':eval_seconds,'original_initial_NLL_reused_cost_avoided':initial_eval_seconds,'current_max_export_bookkeeping_residual':residual,'conservative_additive_planning_envelope':conservative},
        'initial_reference_identity_proof':ref(initial_proof),
        'proposal_worker_seconds_each':960,'proposal_queue_seconds_each':990,'pair_queue_seconds_max':1980,'worker_margin_seconds':960-conservative,
        'time_only_change_reason':'Both original NLL passes would yield903.239s conservative envelope, exceeding870. Earned initial reference reuse removes125.375s; finite960/990 root-approved upper cap retained, without workload or quality margin substitution.',
        'decision':'Resolve six changing original Adam updates and original heldout pilot while amortizing observed setup variance. Cheap exact FULL240/layout/native-VJP proof and strict one-update qualification already passed; do not repeat new F64 fixtures or more training seeds.',
        'separate_scopes':['Measured six-update loop/time/board energy','Observed setup and warmup','Original initial/final common-native NLL','Whole-worker wall including export/bookkeeping; complete-worker board energy remains unknown'],
        'reference_reuse':'Reuse original fixture/statistical/scorer evidence; only identical original actual state+inputs permit score reuse. Current hot7 final state is not assumed identical to historical cached6 state.',
        'no_dispatch_with_running_Large_GRPO':True,'no_hardware_limit_or_convergence_claim':True,'on_timeout':'Retain failure and stop; no automatic cap increase or quality/workload substitution'})
    sources={**old['source_sha256'],**{str(p):sha(p) for p in (Path(__file__),workerpath,readerpath,oldpath,currentpath,costpath,initial_proof,HERE/(STEM+'source-preparation-failure-v1.json'),HERE/(STEM+'prepare-v1.py'),HERE/(STEM+'readout-v1.py'),HERE/'analyze_sft_quality_pair_v1.py',HERE/'analyze_sft_quality_pair_v2.py',HERE/'sft_quality_nll_v1.py',HERE/'sft31-gpu-input-layout-quality-v1-plan.json')}}
    for name in ('job.json','receipt.json','worker/result.json','worker/quality.json'):sources[str(historical/name)]=sha(historical/name)
    quality_policy=read(HERE/'sft31-gpu-input-layout-quality-v1-plan.json')['quality']
    holdout=Path(quality_policy['fixture']);assert sha(holdout)==quality_policy['fixture_sha256'];sources[str(holdout)]=sha(holdout)
    prep=copy.deepcopy(old)
    prep.update(schema='held_original_six_update_hot7_mapped_layout_pilot_v1',scope='Original hot7 in both arms; exact mapped CPU storage in retain; common-original-native NLL outside training helper.',decision='Resolve fresh matched six-changing-update loop/time/energy and original heldout pilot criterion with complete original state/lease/cache gates.',source_sha256=sources,original_quality_policy=quality_policy,actual_one_update_gate=ref(currentpath),six_update_cost=ref(costpath),
        initial_NLL_reference={'actual_reference_metadata':reference_metadata,'initial_adapter_SHA256_per_rank':initial_sha,'source_identity_proof':ref(initial_proof)})
    prep['budget'].update(worker_seconds=960,queue_seconds=990)
    prep['worker_arguments'][prep['worker_arguments'].index('--repeats')+1]='6'
    prep['worker_arguments'] += ['--quality-inputs',str(holdout),'--quality-inputs-sha256',quality_policy['fixture_sha256']]
    prep['fixture_sha256'][str(holdout)]=quality_policy['fixture_sha256']
    expected={'actual_preparation_misses':452*7,'cross_layer_hits':24*7,'logical_H2D_input_bytes':31111299072*7,'explicit_update_clears':7,'passed_backward_layer_releases':59*7,'mapping_opens':113*2+112*5,'mapping_layer_releases':113*2+112*5,'mapping_hits':4*5,'original_scoring_boundaries':[1,7]}
    prep['six_update_exact_training_ledgers']=expected
    prep['qualification_gates'].update(complete_update='All6 exact seven training traversals,3164 misses/168 crosshits/217779093504 logicalH2D/7 clears/413 backward releases; mapped786 opens/releases20 hits; original220 gradient/880 state/Adam6/adapter/ancestor gates.',performance='Fresh exclusive unprofiled six continuous changing updates; score/setup/export scopes separate.',training_quality='Original44-example23repo NLL point and upper95 clusteredbootstrap<=.01 after update6; exact hashes diagnostics; no automatic promotion.')
    templates={}
    for arm in ('control','retain'):
        previous=next(v for k,v in old['queue_templates'].items() if '_'+arm+'_' in k)
        mf=copy.deepcopy(previous);label='sft31_native_CPU_layout_hot7_six_'+arm+'_resume_20261008_v1'
        mf.update(label=label,timeout_seconds=990,decision=prep['decision'],command=[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',str(workerpath),'--run','--plan',str(HERE/(STEM+'admitted-plan-v1.json')),'--mode',arm,'--output','{output}'])
        templates[label]=mf
    prep['queue_templates']=templates
    proof=HERE/(STEM+'CPU-proof-v1.json')
    write(proof,{'schema':'held_original_six_update_source_binding_CPU_proof_v1','status':'PASS','checks':checks,'scoring_events_fixture':events,'fixture_scope':'Actual source method/cleanup checks only; no model/numerical/score outcomes simulated','expected_training_ledgers':expected,'counter_derivation':'Original fixed60-layer training traversal has452 misses24 crosshits per update. Original CPU retained layer0 spans ordinary updates; initial NLL empties it once:113warmup+113update1+5x112later, with20 same-layer CPU hits. Quality calls use original methods and do not enter training ledgers.',
        'original_native_GPU_arithmetic_helper':ref(HERE/'sft31-native-packed-backward-resume-20261008-cache-v1.py'),'selected_original_SFT_snapshot':ref(old['selected_worker_snapshot']),
        'large_source_data_or_checkpoint_hash_repeated':False,'GPU_Docker_framework_calls':0,'actual_training_or_quality_result':None,
        'CPU':{'affinity':[47],'AS_bytes':128*2**20,'actual_VmHWM_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'seconds':time.monotonic()-began}})
    sources[str(proof)]=sha(proof)
    pfile=HERE/(STEM+'preparation-v1.json');write(pfile,prep)
    for arm in ('control','retain'):
        mf=next(v for k,v in templates.items() if '_'+arm+'_' in k)
        write(HERE/(STEM+arm+'-manifest-preparation-v1.json'),{'status':'HELD','default_off':True,'dispatch_allowed':False,'preparation':ref(pfile),'prospective_manifest':mf,'root_manifest_changes':['Only default_off true->false and source closure from admitted plan plus ownplan hash'],'time_cap_requires_root_review':True})
    cpu=read(HERE/'sft31-native-packed-backward-resume-20261008-host-layout-training-readout-preparation-v3.json')
    cpu.update(schema='held_six_update_original_pilot_strict_CPU_readout_v1',source_sha256={**sources,str(pfile):sha(pfile)},expected_result=str(HERE/(STEM+'readout-result-v1.json')),decision=prep['decision'])
    cpu['command']=[value.replace('host-layout-training-readout-v3.py','host-layout-six-update-readout-v2.py').replace('host-layout-training-readout-admitted-plan-v3.json','host-layout-six-update-readout-admitted-plan-v1.json').replace('host-layout-training-readout-result-v3.json','host-layout-six-update-readout-result-v1.json') for value in cpu['command']]
    cfile=HERE/(STEM+'readout-preparation-v1.json');write(cfile,cpu)
    signal.alarm(0)
    print(json.dumps({'status':'HELD_ORIGINAL_SIX_UPDATE_PILOT','GPUpreparation':ref(pfile),'CPUpreparation':ref(cfile),'source_proof':ref(proof),'cost':ref(costpath),'worker':ref(workerpath),'reader':ref(readerpath),'conservative_seconds':conservative,'CPU_VmHWM_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024},indent=2))


if __name__=='__main__':main()
