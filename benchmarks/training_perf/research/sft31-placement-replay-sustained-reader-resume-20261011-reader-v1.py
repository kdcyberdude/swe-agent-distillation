"""Default-off actual-N placement/replay readout; root owns each actual phase."""
import argparse,ast,builtins,hashlib,json,os,sys
from pathlib import Path
from types import ModuleType
H=Path(__file__).resolve().parent
PREFIX='sft31-placement-replay-sustained-reader-resume-20261011-'
SOURCE_PREFIX='sft31-current-placement-replay-sustained-resume-20261011-'
PRIOR_PREFIX='sft31-current-placement-replay-combined-resume-20261011-'
READY='sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-ready-fix-'
BASE=H/(PRIOR_PREFIX+'reader-v1.py')
BASE_SHA='fbff250ec5eaafd49aa77a287a449f158cb52ae9fa86d6bb64068197b505bf89'
PREP=dict(path=str(H/(SOURCE_PREFIX+'prepare-sustained-v1.json')),bytes=229675,sha256='7bdbffab7d3a4dcbbe1155a060bbd772a5178a5bbfbf3b86e5499f2fb3f67cc9')
PRIOR_PREP=dict(path=str(H/(READY+'prepare-sustained-v4.json')),bytes=196649,sha256='5fe03b0d6de2818f9ac53913fe5866a09dbd7a3b496b0f5b2643eff810934bc4')
ROOT_HELPER=dict(path=str(H/(SOURCE_PREFIX+'admission-helper-preparation-v5.py')),bytes=10000,sha256='70df442c500490b1ae95e5659882cc08ab92cab461f3bb7ad2ef442dac97dcc1')
WORKER_SHA='ea60485585f11c3d3d52b57bedd698deb3039e368d3921fa36f8bf22e768cb6e'
CONTROLLER_SHA='3feb69d4a2a05714bd9d0fb4f6811f62ee4b5dd64ddd5aea3cdbc4bba65294df'
TRAINING_SHA='d18417a5fa13bce5bb33f3552c71cd3270ee705f85c737b9a5cecd3fbbda7347'
JOB_LABEL='sft31_current_placement_replay_sustained_resume_20261011_v1'
COHORT='large_SFT_fixed_hardware_aware_rank_placement_v1'
LEASE=dict(path=str(H/'sft31-current-raw-resident-original6-training-readout-resume-20261009-reader-v1.py'),bytes=25120,sha256='3abb16c149a6959de6c1d02ffb2cc0bbbb4442a527798b4a6ed0a07756cba181')
STATE=dict(path=str(H/'sft31-current-GPU-accum-original6-resume-20261010-runtime-reader-v1.py'),bytes=24635,sha256='9c4edcecd3103ff670f43fad603aac11991601f8dadddca2f1d92be3ff162a59')
REQUIRED_KEYS={'GPU_AP','GPU_MF','GPU_source_admission','source_review_passed','root_authorized_after_C0','leases_released','cost','job_label','reader',
    'lease_provider','state_descriptor_provider','root_admission_helper','placement_prerequisites','gate_up_cache_prerequisites','integration_prerequisite'}
COST=dict(CPU=46,math_threads=1,RAM_bytes=4*2**30,wall_seconds=60,source_phase_seconds=45,source_archive_bytes=128*2**20,max_single_source_bytes=16*2**20,
    source_meta_bytes=384*2**20,metadata_source_bytes=256*2**20,raw_route_metadata_bytes=32*2**20,
    finite_payload_bytes=351104240,report_bytes=2*2**20,tiny_gate_bytes=32*2**10)
ROOT_REVIEW=H/(PREFIX+'root-review-v1.json')
def require(ok,message):
    if not ok:raise ValueError(message)
def change(source,seams):
    original=source
    for before,after in seams:require(source.count(before)==1,'One exact actual-N seam: '+before[:80]);source=source.replace(before,after,1)
    inverse=source
    for before,after in reversed(seams):require(inverse.count(after)==1,'One exact actual-N inverse');inverse=inverse.replace(after,before,1)
    require(inverse==original,'Whole closed-reader inverse outside declared actual-N/resource/identity seams');ast.parse(source);return source
def definition(source,name):
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
    return ast.get_source_segment(source,node)
def prepared_workload(meta,reader):
    prior=meta.read(Path(PRIOR_PREP['path']),{'sha256':PRIOR_PREP['sha256']});current=meta.pinned(PREP)
    added={'hardware_aware_placement','placement_prerequisites','gate_up_base_cache','gate_up_cache_prerequisites','expected_cache_counts'}
    allowed={'schema','prepared_utc','job_label','source_check','source_preparation_verification','source_sha256','root_binding','held_commands','future_queue_schema','declared_earned_field_changes','hold_reason'}
    require(set(current)==set(prior)|added and all(current[k]==v for k,v in prior.items() if k not in allowed),
        'Only five earned Arm A fields; protected sustained objective/math/corpus/checkpoint/Adam/UUID/caps exact')
    require(set(current['declared_earned_field_changes'])==set(prior['declared_earned_field_changes'])|added
        and current['source_check']['executed_training_source_sha256']==TRAINING_SHA,'Exact declaration and unchanged combined tensor body')
    place=current['hardware_aware_placement']
    require(place['root_admitted'] is False and place['source_review_passed'] is False and place['numerical_cohort']==COHORT
        and all(place[k] is True for k in ('whole_examples_only','global_batch_membership_unchanged','global_supervised_normalization_unchanged','original_rank_state_seed_checkpoint_Adam_preserved')),
        'Exact fixed placement and original reduction cohort')
    require(current['gate_up_base_cache']==dict(root_admitted=False,source_review_passed=False,layers=list(range(60)),roles=['gate_proj','up_proj'],
        cap_bytes_per_rank=11333468160,represented_input_equality=True,original_native_input_VJP=True,grouped_cached_pair_witness=True)
        and current['expected_cache_counts']==reader.cache_count_contract() and current['gate_up_cache_prerequisites']==reader.cache_prerequisites,
        'Exact dynamic cache accounting/equality/native VJP and frozen prerequisites')
    require(current['placement_prerequisites']==reader.placement_prerequisites,'Exact sustained ancestor and closed original-six identities')
    require(current['sustained_runtime']['mode']=='sustained' and current['sustained_runtime']['productive_seconds_min']==600
        and current['sustained_runtime']['productive_seconds_max']==900 and current['sustained_runtime']['max_updates']==512,'Exact coordinated productive interval/actual-N bounds')
    return current
def root_review_contract(review,meta):
    require(type(review) is dict and REQUIRED_KEYS<=set(review),'Complete15 root keys before provider/source/runtime/finite phases')
    for key,suffix in (('GPU_AP','admitted-sustained-v1.json'),('GPU_MF','queue-manifest-sustained-v1.json'),('GPU_source_admission','root-actual-admission-v1.json')):
        ref=review[key];require(type(ref) is dict and set(ref)=={'path','bytes','sha256'} and ref['path']==str(H/(SOURCE_PREFIX+suffix))
            and type(ref['bytes']) is int and 0<ref['bytes']<=4<<20 and type(ref['sha256']) is str and len(ref['sha256'])==64,'Exact future root reference '+key)
    require(review['job_label']==JOB_LABEL and review['root_admission_helper']==ROOT_HELPER,'Exact sustained label and independently reviewed helper')
    for key,pin in (('lease_provider',LEASE),('state_descriptor_provider',STATE)):require(review[key]==pin,'Exact inherited provider '+key)
    require(review['source_review_passed'] is True and review['root_authorized_after_C0'] is True and review['leases_released'] is True
        and review['cost']==COST,'Exact C0/released-lease/declared-cost authorization')
    current=meta.pinned(PREP)
    for key in ('placement_prerequisites','gate_up_cache_prerequisites'):require(review[key]==current[key],'Exact root prerequisite map '+key)
    integration=review['integration_prerequisite'];require(type(integration) is dict and set(integration)=={'path','bytes','sha256'}
        and str(Path(integration['path']))==integration['path'] and Path(integration['path']).is_absolute()
        and Path(integration['path']).parent==H and Path(integration['path']).name.startswith(SOURCE_PREFIX)
        and type(integration['bytes']) is int and 0<integration['bytes']<=4<<20 and type(integration['sha256']) is str and len(integration['sha256'])==64,
        'Canonical pinned root original-six prerequisite')
    meta.pinned(LEASE);meta.pinned(STATE);meta.pinned(ROOT_HELPER)
def source_admission_gate(meta,review,plan,manifest,root_source,reader):
    current=prepared_workload(meta,reader);admission=meta.pinned(review['GPU_source_admission'])
    require(admission['passed'] and admission['AP']==review['GPU_AP'] and admission['MF']==review['GPU_MF']
        and admission['review']['path']==str(H/(SOURCE_PREFIX+'root-source-review-v1.json')) and admission['mode']=='sustained'
        and admission['actual_productive_updates_required'] is None and admission['actual_productive_updates_max']==512
        and admission['productive_seconds_required_min']==600 and admission['source_files']==len(plan['source_sha256'])==len(current['source_sha256'])+2,
        'Actual root sustained source admission; no six-update cutoff')
    require(root_source['admission_helper']==ROOT_HELPER and root_source['integration_prerequisite']==review['integration_prerequisite'],'Exact reviewed helper and original-six gate')
    for key in ('current_MLP_prerequisites','combined_actual_prerequisites','placement_prerequisites','gate_up_cache_prerequisites'):
        require(plan[key]==current[key]==root_source[key]==plan['root_source_admission'][key],'Four exact root/AP prerequisite maps '+key)
    for key in ('hardware_aware_placement','gate_up_base_cache'):
        require(plan[key]=={**current[key],'root_admitted':True,'source_review_passed':True},'Only reviewed opt-in '+key)
    require(plan['expected_cache_counts']==current['expected_cache_counts'] and plan['source_check']==current['source_check'],'Actual-N cache/source and protected workload exact')
    expected={**current['source_sha256'],PREP['path']:PREP['sha256'],admission['review']['path']:admission['review']['sha256']}
    require(plan['source_sha256']==expected and manifest['source_sha256']=={**expected,review['GPU_AP']['path']:review['GPU_AP']['sha256']},'Exact PREP/AP/MF registry')
    for path,digest in current['source_sha256'].items():require(root_source['reviewed_source_sha256'][path]==digest,'Every mandatory current/placement/cache provider published')
    screen=meta.pinned(review['integration_prerequisite'])
    require(screen['schema']=='root_actual_sustained_integration_prerequisite_v2' and screen['passed'] is True
        and screen['job_label']=='sft31_current_placement_replay_combined_original6_resume_20261011_v1'
        and screen['actual_productive_updates']==6 and screen['actual_original_batch_indices']==list(range(6))
        and screen['source_runtime_counts_and_cleanup_passed'] is True and screen['finite_state_and_terminal_passed'] is True
        and screen['executed_training_source_sha256']==TRAINING_SHA and all(v is False for v in screen['qualification'].values()),
        'Exact closed original-six prerequisite; no fit/quality inheritance')
def dynamic_source(source):
    seams=[('    require(N == 6 and attention[\'rank\']','    require(type(N) is int and 1 <= N <= 512 and attention[\'rank\']'),
        ("plan['sustained_runtime']['mode'] == 'integration'","plan['sustained_runtime']['mode'] == 'sustained'"),
        ("and admission['source_files'] == len(plan['source_sha256']) and admission['actual_productive_updates_required'] == 6,",
         "and admission['source_files'] == len(plan['source_sha256']) and admission['mode'] == 'sustained'\n        and admission['actual_productive_updates_required'] is None\n        and admission['actual_productive_updates_max'] == 512 and admission['productive_seconds_required_min'] == 600,"),
        ('Exact actual integration AP/MF','Exact actual sustained AP/MF'),('Actual untouched root admission of this six-update job','Actual untouched root admission of this bounded sustained job'),
        ('admission-helper-preparation-v1.py','admission-helper-preparation-v5.py'),
        ('source_meta_bytes=160 * 2**20, metadata_source_bytes=32 * 2**20,','source_meta_bytes=384 * 2**20, metadata_source_bytes=256 * 2**20, raw_route_metadata_bytes=32 * 2**20,'),
        ("    original = pinned_source(TP + 'runtime-reader-v5.py')", "    original = pinned_source(TP + 'runtime-reader-v5.py')\n    original = helpers.replace(original, [(\"before=path.stat();cap=96*2**20 if path.name=='result.json' else 4*2**20\", \"before=path.stat();cap=96*2**20 if path.name=='result.json' else COST['raw_route_metadata_bytes'] if path.name in {f'raw-resident-route-rank{rank}.json' for rank in range(6)} else 4*2**20\")])"),
        ("    prefetch = definition(pinned_source(Path(helpers.__file__).name), 'prefetch_stats')", "    prefetch = definition(pinned_source(Path(helpers.__file__).name), 'prefetch_stats')\n    prefetch = helpers.replace(prefetch, [('def prefetch_stats(raw, original_layer):', 'def prefetch_stats(raw, original_layer, N):')])"),
        ('\'record["Work_wait_returned"] == 413\'','\'record["Work_wait_returned"] == 59 * (N + 1)\''),
        ('\'record["represented_byte_checks_returned"] == 827\'','\'record["represented_byte_checks_returned"] == 119 + 118 * N\''),
        ('\'stats["raw_gathers_returned"] == 827\'','\'stats["raw_gathers_returned"] == 119 + 118 * N\''),
        ('\'len(ledger) == 827 and [r["ordinal"] for r in ledger] == list(range(827))\'','\'len(ledger) == 119 + 118 * N and [r["ordinal"] for r in ledger] == list(range(119 + 118 * N))\''),
        ('for repetition in range(7):','for repetition in range(N + 1):'),
        ('\'sum(r["async"] for r in ledger) == 413\'','\'sum(r["async"] for r in ledger) == 59 * (N + 1)\''),
        ('\'"async_gathers":413,"synchronous_gathers":414,"represented_byte_scalar_checks":827\'',
         '\'"async_gathers":59*(N+1),"synchronous_gathers":60+59*N,"represented_byte_scalar_checks":119+118*N\''),
        ("prefetch_namespace['prefetch_stats'](raw, lambda row: layer(row, N))","prefetch_namespace['prefetch_stats'](raw, lambda row: layer(row, N), N)"),
        ('\'step = functions["validate_state"]\'', '\'step = replace(functions["validate_state"], [(\\\'actual["scalar"] == 6\\\', \\\'actual["scalar"] == _actual_updates\\\')])\''),
        ("('actual_productive_updates=1,', 'actual_productive_updates=6,')","('actual_productive_updates=1,', 'actual_productive_updates=_actual_updates,')"),
        ("('all1320_Adam_step_scalars_exactly1=True', 'all1320_Adam_step_scalars_exactly6=True')","('all1320_Adam_step_scalars_exactly1=True', 'all1320_Adam_step_scalars_exactly_actualN=True,expected_Adam_step=_actual_updates')"),
        ('    helpers.ACTIVE, helpers.JOB_LABEL = ACTIVE, JOB_LABEL','    finite = helpers.replace(finite, [(\'    namespace = dict(vars(provider))\', \'    namespace = dict(vars(provider))\\n    namespace["_actual_updates"] = _actual_updates\')])\n    helpers.ACTIVE, helpers.JOB_LABEL = ACTIVE, JOB_LABEL'),
        ("    worker = types.SimpleNamespace(CAP=CAP, counts=training_counts, cache_counts=count_provider.cache_counts, require=require)",
         "    worker = types.SimpleNamespace(CAP=CAP, counts=training_counts, cache_counts=count_provider.cache_counts, cache_count_contract=count_provider.cache_count_contract, require=require)\n    globals()['cache_count_contract'] = count_provider.cache_count_contract"),
        ("    require(all(row['actual_updates'] == 6 and row['layer']['slot_epochs_at_close'] == [617, 210] for row in result['per_rank']),\n        'All six continuous slot epochs and terminal update6')",
         "    N = result['actual_productive_updates']\n    require(type(N) is int and 1 <= N <= 512 and result['mode'] == 'sustained'\n        and 600 <= result['measured_loop']['seconds'] <= 900\n        and all(row['actual_updates'] == N and row['layer']['slot_epochs_at_close'] == [89 + 88 * N, 30 * (N + 1)] for row in result['per_rank']),\n        'Actual N/600-900s common productive interval/dynamic epochs all six')"),
        ("    finite = helpers.finite_pass(meta, runtime_pin, result['qualification'])","    N = result['actual_productive_updates']\n    helpers._actual_updates = N\n    finite = helpers.finite_pass(meta, runtime_pin, result['qualification'])"),
        ("finite['actual_productive_updates'] == 6 and finite['all1320_Adam_step_scalars_exactly6']","finite['actual_productive_updates'] == N and finite['expected_Adam_step'] == N and finite['all1320_Adam_step_scalars_exactly_actualN']"),
        ('full_tensor_report_exported=False, actual_productive_updates=6,','full_tensor_report_exported=False, actual_productive_updates=N, expected_Adam_step=N,'),
        ('single_full_payload_pass=True, all1320_Adam_step_scalars_exactly6=True,','single_full_payload_pass=True, all1320_Adam_step_scalars_exactly_actualN=True,'),
        ('runtime_passed=True, finite_passed=True, actual_productive_updates=6,','runtime_passed=True, finite_passed=True, actual_productive_updates=N,'),
        ('combined_original_six_batch_Adam6_runtime_source_closure_v1','placement_replay_sustained_actualN_runtime_source_closure_v1'),
        ('combined_original_six_batch_Adam6_single_pass_tensor_integrity_v1','placement_replay_sustained_actualN_single_pass_tensor_integrity_v1'),
        ('combined_Adam6_finite_return_tiny_gate_v1','placement_replay_sustained_AdamN_finite_return_tiny_gate_v1'),
        ('Aggregate metadata/provider/finite-header32MiB','Aggregate metadata/provider/finite-header256MiB'),
        ('All logical source/header/metadata inside128MiB','All logical source/header/metadata inside384MiB'),
        ('Aggregate metadata/provider32MiB','Aggregate metadata/provider256MiB'),
        ('Combined source/metadata128MiB','Combined source/metadata384MiB'),
        ('Actual complete Adam6 finite return','Actual complete AdamN finite return')]
    for name,suffix in (('ROOT_REVIEW','root-review-v1.json'),('SOURCE','source-closure-v1.json'),('OUTPUT','runtime-closure-v1.json'),('FINITE_GATE','finite-gate-v1.json'),('FINITE','finite-closure-v1.json')):
        line=next(l for l in source.splitlines() if l.startswith(name+' = H /'));seams.append((line,name+' = H / '+repr(PREFIX+suffix)))
    return change(source,seams)
def load():
    raw=BASE.read_bytes();require(hashlib.sha256(raw).hexdigest()==BASE_SHA,'Exact actually closed combined reader')
    wrapper=ModuleType('private_closed_combined_actualN_reader');wrapper.__file__=str(BASE)
    exec(compile(raw,str(BASE),'exec'),vars(wrapper))
    wrapper.PREFIX,wrapper.JOB_LABEL,wrapper.PREP,wrapper.PRIOR_PREP=SOURCE_PREFIX,JOB_LABEL,PREP,PRIOR_PREP
    wrapper.WORKER_SHA,wrapper.CONTROLLER_SHA,wrapper.ROOT_HELPER=WORKER_SHA,CONTROLLER_SHA,ROOT_HELPER
    wrapper.prepared_workload=prepared_workload;wrapper.root_review_contract=root_review_contract;wrapper.source_admission_gate=source_admission_gate
    reader,provider=wrapper.load();original=reader._composed_source;rendered=dynamic_source(original)
    provider_bytes=reader._provider_bytes+len(raw)+Path(__file__).stat().st_size
    # Retain the exact canonical TP5/cache/placement compile hooks, including callback joins.
    callbacks=dict(_placement_result=lambda a,p,b:reader._placement.placement_result(a,p,b,reader._policy_module,reader._policy),
        _placement_row=lambda row,plan,rank:reader._placement.placement_row(row,plan,rank,reader._policy_module,reader._policy))
    def execution(code,namespace,locals=None):
        if code.co_filename.endswith(':whole_TP_runtime_inverse'):namespace.update(callbacks)
        builtins.exec(code,namespace,locals)
    reader.exec=execution
    builtins.exec(compile(rendered,__file__+':whole_closed_combined_actualN_inverse','exec'),vars(reader))
    reader._provider_bytes=provider_bytes;reader._composed_source=rendered;reader._original_combined_source=original
    reader._root_review_contract=root_review_contract;reader._source_admission_gate=lambda *args:source_admission_gate(*args,reader)
    def entry(path):
        require(path==ROOT_REVIEW and not path.is_symlink() and path.resolve()==path and path.stat().st_size<=4<<20,'Canonical root permit/stat cap before read')
        raw=path.read_bytes();require(len(raw)<=4<<20,'Root permit cap before parse');review=json.loads(raw)
        require(type(review) is dict and REQUIRED_KEYS<=set(review),'Complete15 root keys before provider binding')
        require(review['source_review_passed'] is True and review['root_authorized_after_C0'] is True and review['leases_released'] is True
            and review['cost']==COST and review['job_label']==JOB_LABEL and review['root_admission_helper']==ROOT_HELPER,'Exact root authorization before provider binding')
        reader._entry_review_pin=dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest());reader._provider_bytes+=len(raw)
    reader._entry_contract=entry
    core_close=reader.close
    def close(runtime,helpers,source_close,controller,worker,meta,review):
        prior={k:getattr(worker,k,None) for k in ('read','write')};existed={k:hasattr(worker,k) for k in prior}
        try:
            result=core_close(runtime,helpers,source_close,controller,worker,meta,review)
            N=result['actual_productive_updates'];all6=[]
            require(all(v is False for v in result['qualification'].values()),'No numerical/pilot/broader/fit/gain promotion')
            for rank in range(6):
                cache=meta.read(reader.ACTIVE/f'raw-resident-route-rank{rank}.json')['stats']['layer_protocol']['gate_up_base_cache']
                grouped=meta.read(reader.ACTIVE/f'GPU-accum-update1-grouped-binding-rank{rank}.json')['stats']['reuse']
                require(cache['fit_qualified'] is False and cache['performance_qualified'] is False and 0<cache['input_peak_bytes']<=1259274240
                    and cache['input_peak_bytes']<=cache['peak_bytes']<=11333468160,'Constant retained input/output cap and held qualifications')
                all6.append(dict(rank=rank,cache=cache,grouped_cache_witnesses={k:grouped[k] for k in ('cached_pairs','cached_equal_checks','native_logical_slices_avoided','logical_slice_calls','full_group_GEMMs','sibling_hits')}))
            result.update(numerical_cohort=COHORT,placement_all_actual_N_rank_rows_verified=True,placement_verified_rank_row_count=6*(N+1),
                gate_up_cache_all6=all6,gate_up_cache_counts=worker.cache_counts(N),fit_qualified=False,numerical_qualified=False,performance_qualified=False,
                training_quality_qualified=False,comparable_gain_held=True,
                cache_runtime_scope='Emitted actual equality/count/constant-cap/retirement metadata and unchanged source-pinned joins; no new per-edge chronology.')
            return result
        finally:
            for key,value in prior.items():
                if existed[key]:setattr(worker,key,value)
                elif hasattr(worker,key):delattr(worker,key)
    reader.close=close
    return reader,provider
def main():
    if '--run' not in sys.argv:print('{"default_off":true,"payload_bytes":0,"GPU_calls":0}');return
    require(not sys.flags.optimize and os.sched_getaffinity(0)=={46} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
        and all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')),'CPU46/math1/empty CVD before provider loading')
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--root-runtime-review',type=Path);args=parser.parse_args()
    require(args.root_runtime_review==ROOT_REVIEW,'Literal absolute root permit path')
    reader,provider=load()
    source=definition(provider._scope_source,'main')
    source=change(source,[('actual-finite-gate-v4.json','finite-gate-v1.json'),('ready_fixed_original6_reader_failure_v4','placement_replay_sustained_actualN_reader_failure_v1')])
    namespace={**vars(provider),'PREFIX':PREFIX,'load':lambda:reader,'FAILURE':H/(PREFIX+'failure-v1.json')}
    exec(compile(source,__file__+':retained_tiny_gate_failure_wrapper_inverse','exec'),namespace);namespace['main']()
if __name__=='__main__':main()
