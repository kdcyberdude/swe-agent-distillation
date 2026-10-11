"""Reuse earned native fixtures after the exact closed PM0 finalization failure.

The failed outer job remains failed. All6 native warmup/reset/Adam/raw-drain
receipts qualify fixture provenance only; default-PG/parent teardown, PM timing,
numerical accuracy and full600 qualification remain unknown or unqualified.
"""
import hashlib
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-large-attention-fused-op-'
BASE=HERE/(PREFIX+'numerical-PREP-build-v1.py')
BASE_SHA='77c0f7785b5d933173af4abbdfc033b6e943feccfe081a64695df4adc1c22138'
READOUT=HERE/(PREFIX+'capture-readout-v1.json')
ROOT=HERE.parents[2]
CAPTURE=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-attention-fused-op-capture-v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    path=Path(path)
    if not path.is_absolute() or path.is_symlink() or not path.is_file() or path.stat().st_size>2**20:
        raise ValueError('Closed compact native evidence only')
    return json.loads(path.read_text())


def require(ok, text):
    if not ok:raise ValueError(text)


def earned_witness(args,manifest,summary,plan):
    receipt=read(CAPTURE/'receipt.json')
    require(args.capture_manifest==CAPTURE/'worker/rank2.attention-fixtures/manifest.json'
        and receipt['exit_code']==1 and receipt['finished_utc'] and not receipt['timed_out']
        and receipt['label']==plan['job_label'] and summary['passed'] is False
        and summary['error']=='ValueError: Collector failed while recording baseline'
        and summary['trainer_exit_code']==-9 and summary['collector_exit_codes']==
        {'0':1,'1':0,'2':0,'3':0,'4':0,'5':0} and summary['collector_stop_sent'] is True,
        'Exact closed failed-PM0 capture; never substitute a successful outer result')
    output=CAPTURE/'worker'
    job,rootlaunch=read(CAPTURE/'job.json'),read(CAPTURE/'launch.json')
    launch,config=read(output/'launch.json'),read(output/'config.json')
    require(rootlaunch['command']==receipt['command']==[a.replace('{output}',str(output)) for a in job['command']]
        and rootlaunch['source_sha256']==job['source_sha256']
        and rootlaunch['job_sha256']==sha(CAPTURE/'job.json')
        and rootlaunch['gpus']==job['gpus']==list(range(6)) and rootlaunch['uuids']==plan['GPU_UUIDs']
        and job['label']==plan['job_label'] and launch['controller_pid']==rootlaunch['pid']
        and launch['plan_sha256']==sha(args.capture_plan)
        and manifest['rank']==2 and manifest['GPU_UUID']==plan['GPU_UUIDs'][2]
        and manifest['original_arithmetic_changed'] is False,
        'Actual closed queued native process/source/fixture identity')
    evidence=[CAPTURE/n for n in ('receipt.json','job.json','launch.json')]
    evidence += [output/n for n in ('summary.json','result.json','launch.json','config.json')]
    evidence += [args.capture_plan,args.capture_manifest,BASE,Path(__file__).resolve()]
    ranks=[];rows=[];initial=set();updated=set();layouts={}
    for rank in range(6):
        paths=[output/f'rank{rank}.{suffix}.json' for suffix in ('result','boot','SFT600-observer')]
        paths.append(output/f'rank{rank}.json')
        for path in paths:read(path)  # Enforce1MiB before the unchanged native validator.
        result,boot=read(paths[0]),read(paths[1]);raw=read(paths[3])
        require(not (output/f'rank{rank}.failure.json').exists()
            and result['rank']==boot['rank']==raw['rank']==rank and boot['token']==config['token']
            and result['rows']==raw['rows'] and result['updates']==result['optimizer_steps']==1
            and result['actual_input_tokens']==plan['operation']['actual_tokens'][rank]
            and result['cleanup_complete'] is True and result['complete_group_autograd'] is True
            and result['all220_LoRA_gradients'] is True and result['raw_gathers']==240,
            'Actual all6 original reset/one measured update/complete raw cleanup')
        names=[r['phase'] for r in result['phases']]
        tail=['final_native_drain_begin','final_native_drain_complete',
            'raw_process_group_cleanup_begin','raw_process_group_cleanup_complete','operation_complete']
        require(names[-5:]==tail and len(result['rows'])==2
            and all(r['repetition']==i and r['warmup']==(i==0) and r['optimizer_step']==1
                and r['completion']['full60'] is True and r['completion']['groups']==15
                and r['completion']['windows']==30 and r['completion']['stable_trainable_tensors']==220
                and r['completion']['create_graph'] is False and r['raw_gathers']==120
                for i,r in enumerate(result['rows'])), 'Earned full60 native cursor/drains in both actual passes')
        if rank==2:require(manifest['PID']==boot['pid'],'Original fixture producer PID')
        initial.add(result['original_adapter_sha256']);updated.add(result['postupdate_adapter_sha256'])
        rows.append(raw);evidence+=paths
        ranks.append(dict(rank=rank,PID=boot['pid'],optimizer_steps=1,raw_gathers=240,
            native_cleanup_complete=True,warmup_seconds=result['rows'][0]['step_seconds'],
            measured_update_seconds=result['rows'][1]['step_seconds']))
    require(len(initial)==len(updated)==1 and initial!=updated,'Same genuine changed adapter across all6 ranks')
    combined=read(output/'result.json')
    require(combined['uuids']==plan['GPU_UUIDs'] and combined['inputs_sha256']==manifest['input_source_sha256']
        ==plan['source_sha256'][plan['inputs']] and combined['measured_loop']['updates']==1
        and len(combined['per_rank'])==6
        and all(combined['per_rank'][i]['rows']==rows[i]['rows'] for i in range(6)),
        'Original all-gathered actual rows/input/source before final native drain')
    path=HERE/'baseline32k-large-SFT600-observer-controller-v1.py'
    require(sha(path)==plan['source_sha256'][str(path)],'Pinned unchanged native observer validator')
    spec=importlib.util.spec_from_file_location('closed_native_observer_validator',path)
    native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
    native.validate_observer_outputs(output,rows,plan)
    evidence.append(path)
    terminal_path=output/'pm/gpu0/capture.jsonl'
    with terminal_path.open('rb') as handle:
        handle.seek(max(0,terminal_path.stat().st_size-16384));terminal=handle.read(16384)
    last=[json.loads(line) for line in terminal.splitlines()[-2:]]
    require(last[0]['type']=='final_timestamp_instability' and last[0]['stage']=='after_metrics'
        and last[0]['index']==0 and last[1]==dict(type='error',capture_valid=False,
            detail='Stopped object timestamp mapping changed during finalization'),
        'Known observer finalization error, rather than native training failure')
    for row in manifest['records']:
        layouts[row['label']]={}
        for name in ('q','incoming'):
            item=row['tensors'][name];shape=item['shape']
            dense=[shape[1]*shape[2],shape[2],1]
            require(item['original_strides']==dense,'Actual q/incoming operation timing must retain dense layout')
            layouts[row['label']][name]=dict(shape=shape,original_strides=dense,dense_match=True)
    pins={str(p):sha(p) for p in evidence}
    readout=dict(schema='baseline32k_large_native_fixture_failed_PM_readout_v1',passed=True,
        meaning='Compact native fixture provenance checks passed; the outer experiment remains failed.',
        actual_outer_exit_code=1,actual_outer_queue_receipt=dict(path=str(CAPTURE/'receipt.json'),sha256=sha(CAPTURE/'receipt.json')),
        actual_trainer_exit_code=-9,failed_observer=0,actual_collector_exit_codes=summary['collector_exit_codes'],
        actual_fixture_manifest=dict(path=str(args.capture_manifest),sha256=sha(args.capture_manifest)),
        native_all6_cleanup_complete=True,fixture_provenance_qualified=True,root_attempt=manifest['root_attempt'],
        ranks=ranks,original_adapter_sha256=next(iter(initial)),postupdate_adapter_sha256=next(iter(updated)),
        represented_q_incoming_layouts=layouts,native_evidence_sha256=pins,
        observer_error=dict(path=str(terminal_path),closed_bytes=terminal_path.stat().st_size,
            retained_tail_bytes=len(terminal),retained_tail_sha256=hashlib.sha256(terminal).hexdigest(),terminal=last),
        actual_fixture_payload_reads=0,fixture_payload_bytes=manifest['payload_bytes'],
        native_raw_drain_verified=True,default_process_group_and_parent_teardown_verified=False,
        bandwidth_qualified=False,whole_job_timing_qualified=False,full600_qualified=False,
        incoming_nonzero_verified=None,numerical_qualified=False,pilot_quality_qualified=False,broader_quality_qualified=False)
    with READOUT.open('x') as handle:json.dump(readout,handle,separators=(',',':'));handle.write('\n')
    return dict(path=str(args.capture_manifest),sha256=sha(args.capture_manifest),payload_bytes=manifest['payload_bytes'],
        original_native_cleanup_verified=True,native_evidence_sha256={**pins,str(READOUT):sha(READOUT)},
        readout=dict(path=str(READOUT),sha256=sha(READOUT)))


def main():
    source=BASE.read_text();require(hashlib.sha256(source.encode()).hexdigest()==BASE_SHA,'Frozen success-only builder')
    old='''    if (summary.get("passed") is not True or summary.get("trainer_exit_code")!=0 or
            summary.get("updates")!=1 or any(code!=0 for code in summary.get("collector_exit_codes",{}).values())):
        raise ValueError("Closed original warmup/reset/one-update/drain/cleanup required")
'''
    edits=[(old,''),('    witness=summary["observer"][2]["attention_fixture"]\n',
        '    witness=_earned_witness(args,manifest,summary,plan)\n'),
        ('    references=[args.capture_manifest,summary_path,args.capture_plan,Path(__file__).resolve()]\n',
         '    references=[Path(p) for p in witness["native_evidence_sha256"]]\n'),
        ('    # Protected metadata validation only. No authority, fixture payload or GPU is created.\n',
         '    prepared.update(native_capture_readout=witness["readout"],capture_outer_exit_code=1,\n'
         '        capture_failed_observer=0,capture_parent_teardown_verified=False,capture_bandwidth_qualified=False)\n'
         '    # Protected metadata validation only. No authority, fixture payload or GPU is created.\n')]
    changed=source
    for before,after in edits:
        require(changed.count(before)==1,'Exact minimal closed-observer metadata seam');changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(edits):
        if after:inverse=inverse.replace(after,before,1)
        else:inverse=inverse.replace('    if (plan.get("default_off")',before+'    if (plan.get("default_off")',1)
    require(inverse==source,'Whole success-only builder inverse outside explicit observer-failure acceptance')
    namespace=dict(__name__='private_closed_native_fixture_builder',__file__=str(Path(__file__).resolve()),
        _earned_witness=earned_witness)
    exec(compile(changed,__file__+':closed_native_metadata_only','exec'),namespace)
    namespace['main']()


if __name__=='__main__':main()
