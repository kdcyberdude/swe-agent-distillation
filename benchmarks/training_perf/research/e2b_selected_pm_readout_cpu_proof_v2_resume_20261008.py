"""Independent stdlib synthetic PM admission/counter-gate proof; no actual outputs."""
import ast
import copy
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
READER = HERE / 'e2b_selected_pm_readout_v2_resume_20261008.py'
PRESPEC = HERE / 'e2b-selected-PM-readout-resume-20261008-preparation-v2.json'


def main():
    began = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    spec = importlib.util.spec_from_file_location('_selected_PM_reader_CPU_proof', READER)
    e = importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
    checks = []
    def check(value, name):
        if not value:raise AssertionError(name)
        checks.append(name)
    def rejects(call, name):
        try:call()
        except (ValueError, KeyError):checks.append(name);return
        raise AssertionError(name + ' accepted')
    original = HERE/'e2b_selected_pm_readout_resume_20261008.py'
    old_predicate = "require(read(path / f'worker/rank{rank}.json') == result['per_rank'][rank], 'Raw rank/result record differs')"
    new_predicate = "require(read(path / f'worker/rank{rank}.json') == {'rank': rank, 'rows': result['per_rank'][rank]['rows']}, 'Raw rank/result record differs')"
    source = READER.read_text()
    check(source.count(new_predicate)==1 and source.replace(new_predicate,old_predicate)==original.read_text(),
          'entire original source byte-exact after sole raw schema predicate reversal')
    p = e.read(PRESPEC);g = e.read(p['expected']['plan']['path']);prep = e.read(p['preparation']['path'])
    e.protected_plan(g, prep, p['expected'])
    check(g['default_off'] is False and set(g) - set(prep) == e.ROOT_FIELDS, 'actual v4 default_offFalse/two root metadata/source superset admission PASS')
    for key, value in [('default_off', True), ('dispatch_admitted', False), ('sft_arguments', [])]:
        bad = copy.deepcopy(g);bad[key] = value
        rejects(lambda: e.protected_plan(bad, prep, p['expected']), 'changed actual protected field rejected: ' + key)
    bad = copy.deepcopy(g);del bad['sft_arguments']
    rejects(lambda: e.protected_plan(bad, prep, p['expected']), 'missing original wrapper sft_arguments rejected before metrics')
    bad = copy.deepcopy(g);bad['root_other'] = True
    rejects(lambda: e.protected_plan(bad, prep, p['expected']), 'third root metadata field rejected')
    bad = copy.deepcopy(g);bad['source_sha256'][g['sft_worker']] = 'changed'
    rejects(lambda: e.protected_plan(bad, prep, p['expected']), 'original local source pin replacement rejected')
    result = subprocess.run([sys.executable, str(READER)], capture_output=True, text=True, check=True)
    check(json.loads(result.stdout)['counter_reads'] == 0, 'default-off requires no plan/output/counter reads')
    with tempfile.TemporaryDirectory() as temporary:
        tmp = Path(temporary);path = tmp / p['expected']['label'];(path / 'worker/pm/code').mkdir(parents=True)
        (path / 'worker/pm_sync').mkdir();(path / 'sources').mkdir()
        def write(target, value):
            target.parent.mkdir(parents=True, exist_ok=True);target.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n');return e.sha(target)
        def archive(name, raw):
            import hashlib
            digest = hashlib.sha256(raw).hexdigest();(path / 'sources' / digest).write_bytes(raw);return digest
        # Real small source files only, including original SFT/config/loader
        # bindings. Large binaries/tensor fixtures are deliberately absent.
        names = [g[k] for k in ('controller', 'rank_adapter', 'sft_worker', 'norm_entry', 'norm_kernel',
                                'composition_entry', 'compact_wrapper', 'pointer_wrapper')]
        names += [g['controller_fork']['original_controller'], str(HERE.parent / 'energy.py'),
                  str(HERE / 'pm_sft_pcie_nvml_v1.py'), str(e.ROOT / 'models/gemma-4-E2B-it/config.json')]
        sources = {name: archive(name, Path(name).read_bytes()) for name in names}
        external = {}
        for i in range(4):
            name = tmp / f'external-runtime-{i}.txt';name.write_text(f'synthetic-external-{i}')
            external[str(name)] = e.sha(name)
        runtime = {g['controller_fork']['original_controller']: sources[g['controller_fork']['original_controller']], **external}
        attachment = {'runtime_required_sha256': runtime}
        attachment_path = g['PM']['collector_attachment']['path']
        attachment_sha = archive(attachment_path, (json.dumps(attachment) + '\n').encode());sources[attachment_path] = attachment_sha
        reference = tmp / 'selected-reference';(reference / 'worker').mkdir(parents=True)
        fakeprep = copy.deepcopy(prep);fakeprep.update(source_sha256=sources, external_runtime_sha256=external)
        fakeprep['PM']['collector_attachment']['sha256'] = attachment_sha
        fakeprep['repeatability']['reference_job'] = str(reference)
        preparation = tmp / 'preparation.json';prep_sha = write(preparation, fakeprep)
        plan = copy.deepcopy(fakeprep);plan.update(dispatch_admitted=True, default_off=False,
            root_independent_source_review=g['root_independent_source_review'],
            root_independent_source_review_sha256=g['root_independent_source_review_sha256'])
        planpath = p['expected']['plan']['path'];digest = archive(planpath, (json.dumps(plan, indent=2) + '\n').encode())
        closure = {**sources, planpath: digest}
        manifest = e.read(HERE / 'e2b-selected-PM-resume-20261008-manifest-v4.json');manifest['source_sha256'] = closure
        manifest_sha = write(path / 'job.json', manifest)
        command = [v.replace('{output}', str(path / 'worker')) for v in manifest['command']]
        launch = {'job_sha256': manifest_sha, 'command': command, 'source_sha256': closure, 'decision': manifest['decision'],
                  'gpus': list(range(6)), 'cores': list(range(26)), 'uuids': plan['uuids'],
                  'environment': {'CUDA_VISIBLE_DEVICES': ','.join(plan['uuids']), 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',
                                  'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4'}}
        queue = {'label': manifest['label'], 'command': command, 'decision': manifest['decision'], 'gpus': list(range(6)),
                 'reason': 'completed', 'exit_code': 0, 'timed_out': False, 'wall_seconds': 20.}
        write(path / 'launch.json', launch);write(path / 'receipt.json', queue)
        token = 'a' * 48;output = str(path / 'worker')
        cfg = {'selected_plan': planpath, 'selected_plan_sha256': digest, 'rank_adapter_sha256': sources[plan['rank_adapter']],
               'worker_sha256': sources[plan['sft_worker']], 'repetition': 1, 'output': output, 'uuids': plan['uuids'], 'token': token}
        write(path / 'worker/pm_sync/config.json', cfg)
        identity = {key: 'synthetic-identity' for key in e.IDENTITY};identity.update(model='e2b', world_size=6, uuids=plan['uuids'])
        result = {**identity, 'campaign_mutations': 0, 'diagnostic_timing': True, 'full_adapter_export': False, 'per_rank': []}
        ref = {**identity, 'per_rank': []}
        sft = Path(plan['sft_worker']).read_text();anchors = e.boundary_lines(sft);phases = e.phase_lines(sft)
        first = next(n.lineno for n in ast.parse(sft).body if isinstance(n, ast.FunctionDef) and n.name == 'main')
        layers = e.read(names[-1])['text_config']['layer_types'].count('sliding_attention')
        original = [*plan['trainer_arguments'], '--output', output]
        ready, starts, stops = [], [], []
        for rank in range(6):
            rows = []
            for rep in range(2):
                row = {key: 1 for key in e.ROW_KEYS};row.update(repetition=rep, warmup=rep==0, profiled=False,
                    adapter_grad_norm=1., gradient_sha256=('a' if rep == 0 else 'b') * 64,
                    input_tokens=plan['protocol']['all_rank_input_tokens'][rank], global_loss_contribution=.5,
                    optimizer_step=1, phase_energy={'forward':[{'seconds':1.}], 'backward':[{'seconds':1.}]}, energy={'seconds':3.})
                rows.append(row)
            per = {'rank':rank, 'initial_adapter_sha256':'c'*64, 'parameter_names':[f'p{i}' for i in range(100)], 'rows':rows}
            result['per_rank'].append(per);ref['per_rank'].append({**copy.deepcopy(per), 'rows':copy.deepcopy(rows)+[copy.deepcopy(rows[1]) for _ in range(5)]})
            write(path / f'worker/rank{rank}.json', {'rank': rank, 'rows': rows})
            adapter = {'schema':'e2b_selected_PM_rank_runtime_v1','rank':rank,'completed':True,'plan_sha256':digest,
                'entry_sha256':sources[plan['rank_adapter']],'original_SFT_source_sha256':cfg['worker_sha256'],'original_SFT_source_forks':0,
                'selected_norm_arm':'fused','selected_compact_pointer':True,'energy_boundary_delegations':1,
                'BoardEnergy_snapshot_restored':True,'norm_loader_restored':True,'all_nested_loaders_restored':True,
                'patched_nested_loader_count':2,'original_SFT_arguments':original,'CPU_affinity':list(range(24)),
                'tensor_clones':0,'tensor_captures':0,'Kineto_enabled':False,'performance_evidence':False,'quality_evidence':False,'automatic_promotion':False,
                'boundary':{'completed':True,'active':False,'calls':6,'boundary_lines':anchors,'phase_lines':{str(k):v for k,v in phases.items()},
                            'original_main_filename':plan['sft_worker'],'original_main_first_line':first}}
            norm = {'schema':'e2b_fused_norm_SFT_runtime_v1','rank':rank,'completed':True,'plan_sha256':digest,
                'entry_sha256':sources[plan['norm_entry']],'kernel_sha256':sources[plan['norm_kernel']],'norm_arm':'fused',
                'candidate_active':True,'original_norm_method_restored':True,'original_composition_delegations':1,
                'original_SFT_source_forks':0,'heldout_no_grad_uses_original_norm':True,'unscaled512_uses_original_norm':True,
                'automatic_promotion':False,'calls':{'native_unsupported':1,**{a+'_'+t:1 for a in ('forward','backward') for t in ('1536_scale1','256_scale1','512_scale1','256_scale0')}}}
            active = rank in (2,3,4);tokens = rows[1]['input_tokens']
            common = {'rank':rank,'completed':True,'plan_sha256':digest,'actual_original_SFT_argv':original}
            pointer = {**common,'arm':'pointer','QK_calls':layers*4 if active else 0,'dP_calls':layers*2 if active else 0,
                'live_layouts':[{'operation':op,'tokens':tokens,'operand_stride':[256,2048,1]} for op in ('QK','dP')] if active else []}
            compact = {**common,'arm':'compact','backward_calls':layers*2 if active else 0,
                'live_layouts':[{'tokens':tokens,'query_stride':[tokens*2048,256,2048,1],'incoming_stride':[tokens*2048,2048,256,1]}] if active else []}
            composition = {'schema':'e2b_compact_pointer_composition_runtime_v1','rank':rank,'arm':'compact','completed':True,
                'plan_sha256':digest,'entry_source_sha256':sources[plan['composition_entry']],'original_SFT_delegations':1,
                'original_SFT_source_forks':0,'compact_backward_enabled':True,'pointer_products_enabled_in_both_arms':True,'automatic_promotion':False}
            for name, value in [('selected-PM-runtime',adapter),('fused-norm-runtime',norm),('pointer-product-runtime',pointer),('compact-runtime',compact),('compact-pointer-runtime',composition)]:write(path/f'worker/{name}-rank{rank}.json',value)
            r={'token':token,'rank':rank,'uuid':plan['uuids'][rank],'world':6,'pid':100+rank,'pgid':100+rank,'repetition':1,
               'worker_sha256':cfg['worker_sha256'],'selected_plan_sha256':digest,'boundary_lines':anchors}
            a={'token':token,'rank':rank,'monotonic_before_ns':1000,'monotonic_after_ns':1010,'energy_monotonic_seconds':1005e-9}
            b={'token':token,'rank':rank,'monotonic_before_ns':3000001000,'monotonic_after_ns':3000001010,'energy_monotonic_seconds':3.+1005e-9}
            ready.append(r);starts.append(a);stops.append(b)
            for kind,value in [('ready',r),('start',a),('stop',b)]:write(path/f'worker/pm_sync/rank{rank}.{kind}.json',value)
        write(path/'worker/result.json',result);refsha=write(reference/'worker/result.json',ref)
        write(reference/'receipt.json',{'reason':'completed','exit_code':0,'timed_out':False})
        lab=e.ROOT/'grpo_workstation_lab/orchestration';leases=[str(lab/'lease.lock')]+[str(lab/'gpu-leases'/(u+'.lock')) for u in plan['uuids']]
        owner={'active_lab_jobs':[],'gpus':{'2':{'uuid':plan['uuids'][2],'owners':[]}}}
        code={name:sources[name] for name in [plan['controller'],plan['rank_adapter'],plan['sft_worker'],str(HERE.parent/'energy.py'),str(HERE/'pm_sft_pcie_nvml_v1.py')]}
        for name,h in code.items():(path/'worker/pm/code'/Path(name).name).write_bytes(Path(name).read_bytes())
        receipt={'status':'selected_rank_diagnostic_completed','enabled':True,'collector_exit_code':0,'trainer_exit_code':0,
            'selected_physical_gpu':2,'selected_rank':2,'selected_uuid':plan['uuids'][2],'repetition':1,'selected_plan_sha256':digest,
            'selected_controller_source_fork_sha256':plan['controller_source_fork_sha256'],'original_SFT_source_forks':0,'Kineto_enabled':False,
            'sampling_seconds_max':15,'trainer_timeout_seconds':150,'collection_timeout_seconds':120,'profiler_extra_gpu_bytes_max':32*2**20,
            'native_training_rss_bytes_max':207*2**30,'collection_rss_bytes_max':2**30,'collection_cpu_seconds_max':120,
            'output_sha256':{},'source_sha256':code,'collector_manifest_sha256':attachment_sha,'collector_runtime_sha256':runtime,
            'trainer_cpu_cores':list(range(24)),'collection_cpu_cores':[24,25],'peak_collection_rss_bytes':1,'peak_collection_cpu_seconds':1.,
            'peak_summed_native_training_rss_bytes':1,'trainer_command':[str(e.ROOT/'benchmarks/.venv/bin/python'),'-m','torch.distributed.run','--standalone','--nnodes=1','--nproc-per-node=6','--',plan['rank_adapter'],'--run','--worker-sha256',cfg['worker_sha256'],'--',*plan['trainer_arguments'],'--output',output],
            'inherited_lease_paths_fds':dict(zip(leases,range(3,10))),'native_training_ready':ready,'rank_starts':starts,'rank_stops':stops,
            'native_training_pids':list(range(100,106)),'baseline_graphics_pids':[],'owners_before_training':owner,'paused_native_training_baseline':owner}
        write(path/'worker/pm/receipt.json',receipt)
        test={**p,'expected':{**p['expected'],'manifest_sha256':manifest_sha,'plan':{'path':planpath,'sha256':digest}},
              'preparation':{'path':str(preparation),'sha256':prep_sha},'reference':{'job':str(reference),'result_sha256':refsha}}
        item=e.admission(path,test)
        check(item['repeated']['all12_first_two_rows_exact'] and len(item['witnesses'])==6,
              'full synthetic v4 archive/root metadata/external-runtime split/argv/all6 witnesses/admission PASS')
        check(e.read(path/'worker/rank2.json') == {'rank':2,'rows':result['per_rank'][2]['rows']} and
              set(result['per_rank'][2]) > {'rank','rows'}, 'actual raw rank+rows versus expanded gathered schema positive')
        for changed in [{'rank':3,'rows':result['per_rank'][2]['rows']},
                        {'rank':2,'rows':[{**row,'gradient_sha256':'wrong'} for row in result['per_rank'][2]['rows']]}]:
            write(path/'worker/rank2.json',changed)
            rejects(lambda:e.admission(path,test),'actual raw schema rank or rows mismatch rejected '+str(len(checks)))
        write(path/'worker/rank2.json',{'rank':2,'rows':result['per_rank'][2]['rows']})
        for key,value in [('wall_seconds',180.0001),('exit_code',1),('timed_out',True)]:
            altered={**queue,key:value};write(path/'receipt.json',altered)
            rejects(lambda:e.admission(path,test),'full admission negative queue field: '+key)
        write(path/'receipt.json',queue)
        bad=copy.deepcopy(result);bad['per_rank'][2]['rows'][1]['gradient_sha256']='wrong'
        rejects(lambda:e.exact_rows(bad,ref),'single rank/update gradient mismatch rejects before counter parsing')
        bad=copy.deepcopy(result);bad['per_rank'][5]['rows'][0]['global_loss_contribution']=9
        rejects(lambda:e.exact_rows(bad,ref),'warmup loss mismatch rejects before counter parsing')
        wrong=copy.deepcopy(receipt);wrong['inherited_lease_paths_fds'].pop(leases[0]);write(path/'worker/pm/receipt.json',wrong)
        rejects(lambda:e.admission(path,test),'missing inherited LAB held lease rejects')
        write(path/'worker/pm/receipt.json',receipt)
        # Shared frozen counter helpers: all five values, immutable online/final
        # equality, guard exclusion, conservative clock edges and phase identity.
        samples=[{'type':'sample','index':i,'discard_first':i==0,'start_cpu_ns':i*1000,'end_cpu_ns':(i+1)*1000,
                  'metric_values_bytes':[32.,64.,96.,512.,1024.]} for i in range(5)]
        raw=[{**copy.deepcopy(row),'type':name} for name in ('sample_observation','final_sample_before_validation','sample') for row in samples]
        check(len(e.five.validate_raw_five(raw))==5,'five-column online/final/sample integrity PASS')
        for column,value in [(3,-1.),(4,float('nan'))]:
            bad=copy.deepcopy(raw)
            for row in bad:
                if row['index']==1:row['metric_values_bytes'][column]=value
            rejects(lambda:e.five.validate_raw_five(bad),'invalid PCIe five-column value rejects '+str(column))
        bad=copy.deepcopy(raw);bad[-1]['metric_values_bytes'][2]+=1
        rejects(lambda:e.five.validate_raw_five(bad),'changed final sample versus online rejects')
        covered=e.strict.contained_five(samples,{'certain_start_ns':1000,'certain_end_ns':4100},
            {'offset_min_cpu_minus_monotonic_ns':0,'offset_max_cpu_minus_monotonic_ns':100})
        check(covered['first_index']==2 and covered['last_index']==3 and covered['covered_ns']==2000
            and covered['uncovered_certain_scope_ns']==1100 and covered['whole_scope_bytes'] is None,
            'guard and uncertain edges excluded; covered denominator exact; no unknown bytes interpolation')
        rejects(lambda:e.strict.capture_integrity([{'type':'config','num_passes':2,'availability_verified_on_device':True}]),'multipass collector rejects')
        rejects(lambda:e.strict.capture_integrity([{'type':'config','num_passes':1,'availability_verified_on_device':True},
            {'type':'decode','return_code':0,'overflow':1,'stop_reason':0}]),'overflow collector rejects')
        def event(name,at):return {'event':name,'rank':2,'token':'x','monotonic_before_ns':at,'monotonic_after_ns':at+10,'energy_monotonic_seconds':(at+5)/1e9}
        events=[event(n,t) for n,t in zip(['forward_start','forward_end','backward_start','backward_end'],[1000,2000,2200,4000])]
        check(len(e.strict.phase_windows(events,'x',2,1))==2,'phase snapshot source/token/count/bracket contract PASS')
        for bad in [events[:-1],list(reversed(events)),[{**r,'token':'wrong'} for r in events]]:
            rejects(lambda:e.strict.phase_windows(bad,'x',2,1),'wrong phase count/order/token rejects '+str(len(checks)))
        rejects(lambda:e.strict.rank_window({**events[0],'energy_monotonic_seconds':1},events[1]),'wrong BoardEnergy clock rejects')
    check('torch' not in sys.modules,'final zero Torch/model/tensor engine imports')
    elapsed=time.monotonic()-began;rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    check(elapsed<110 and rss<2*2**30,'bounded CPU proof resource cap')
    proof={'schema':'e2b_selected_PM_readout_CPU_proof_v1','status':'PASS','checks':checks,'check_count':len(checks),
        'reader_sha256':e.sha(READER),'prespec_sha256':e.sha(PRESPEC),'proof_source_sha256':e.sha(__file__),
        'wall_seconds':elapsed,'peak_RSS_bytes':rss,'CPU_affinity':sorted(os.sched_getaffinity(0)),
        'Torch_imports':0,'GPU_calls':0,'actual_new_counter_or_training_output_reads':0,
        'scope':'Actual v4 plan/protected root metadata checked before outcomes; full synthetic queue/archive/driver runtime/selected loader+trajectory/lease/PID/argv admission with reduced small source inventory, no actual binary or tensor fixture loads. Original frozen helper finite/five-column/guard/clock/contained/phase negatives. Real availability/stopped-image full capture remains actual readout responsibility.'}
    target=HERE/'e2b-selected-PM-readout-resume-20261008-CPU-proof-v2.json'
    with target.open('x') as f:json.dump(proof,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'status':'PASS','checks':len(checks),'sha256':e.sha(target),'wall_seconds':elapsed,'RSS_bytes':rss}))


if __name__=='__main__':main()
