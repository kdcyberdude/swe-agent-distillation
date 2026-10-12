"""Bounded retained synthetic-native operation closure; never imports frameworks."""
import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import resource
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
P='grpo31-astra-native-cycle-resume-20261011-'
LABEL='grpo31_resident_vjp_synthetic_root_controller_resume_20261011_v2'
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL


class Reader:
    def __init__(self):self.counts={'source':0,'metadata':0};self.refs=[];self.cache={}
    def read(self,path,kind='metadata',expected=None):
        path=Path(path)
        if path in self.cache:raw,ref=self.cache[path]
        else:
            before=path.stat();limit={'source':16*2**20,'metadata':8*2**20}[kind]
            assert 0<before.st_size<=limit and self.counts[kind]+before.st_size<=limit
            with path.open('rb') as f:raw=f.read(before.st_size+1)
            after=path.stat();sig=lambda s:(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
            assert sig(before)==sig(after) and len(raw)==before.st_size
            ref=dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
            self.counts[kind]+=len(raw);self.refs.append(ref);self.cache[path]=(raw,ref)
        if expected is not None:assert expected==ref
        return raw
    def json(self,path,expected=None):return json.loads(self.read(path,expected=expected))


def numeric(result):
    assert result['schema']=='grpo31_resident_vjp_synthetic_operation_v2' and result['passed'] is True
    assert result['shape_NK']==[2048,5376] and result['group_size']==32
    assert result['FP64_calls']==0 and result['reference_dtype']=='FP32' and result['represented_operand_dtype']=='BF16'
    assert result['actual_native_marlin'] is True and result['optimizer_steps']==0
    assert all(result[name] is False for name in ('actual_checkpoint_inverse_qualified','full_policy_gradient_qualified','full_cycle_qualified'))
    assert 0<result['additional_peak_bytes']<=2*2**30
    assert [row['rows'] for row in result['cases']]==[1,2,6,64]
    for row in result['cases']:
        for phase in ('forward','input_vjp'):
            value=row[phase];assert value['passed'] is True
            assert 0<=value['relative_l2']<=.01 and 0<=value['reference_relative_l2_spread']<=.0001
            assert value['outliers']==value['reference_outliers']==0 and 0<=value['max_bound_ratio_with_uncertainty']<=1
            assert type(value['near_zero_reference_count']) is int and value['near_zero_reference_count']>=0
            assert all(math.isfinite(v) for k,v in value.items() if type(v) is float)
            q=value['error_quantiles_50_95_99'];assert len(q)==3 and 0<=q[0]<=q[1]<=q[2]<=value['absolute_error_max']


def close():
    began=time.monotonic();r=Reader();out=JOB/'worker/resident-vjp'
    job=r.json(JOB/'job.json');launch=r.json(JOB/'launch.json');receipt=r.json(JOB/'receipt.json')
    result=r.json(out/'result.json');terminal=r.json(out/'terminal.json');permit=r.json(out/'worker-permit.json')
    numeric(result)
    assert receipt['label']==job['label']==LABEL and receipt['exit_code']==0 and not receipt['timed_out']
    assert receipt['reason']=='completed' and 0<receipt['wall_seconds']<180
    assert receipt['command']==launch['command']
    assert [x.replace('{output}',str(JOB/'worker')) for x in job['command']]==receipt['command']
    assert launch['job_sha256']==hashlib.sha256(r.read(JOB/'job.json')).hexdigest()
    assert launch['source_sha256']==job['source_sha256'] and launch['gpus']==job['gpus']==receipt['gpus']==[0]
    assert job['cpu_threads']==job['worker_threads']==1 and job['max_ram_gib']==4
    assert job['max_gpu_memory_mib']=={'0':4096} and job['timeout_seconds']==180
    cmd=receipt['command'];ap_path=Path(cmd[cmd.index('--ap')+1]);ap_raw=r.read(ap_path);ap=json.loads(ap_raw)
    assert hashlib.sha256(ap_raw).hexdigest()==cmd[cmd.index('--ap-sha256')+1]==terminal['ap_sha256']
    assert terminal['passed'] is True and terminal['worker_exit_code']==0 and terminal['owned_group_closed'] is True
    assert terminal['actual_GPU_semantics_passed'] is True and terminal['whole_cycle_qualified'] is False
    assert terminal['result_sha256']==hashlib.sha256(r.read(out/'result.json')).hexdigest()
    assert result['permit_sha256']==hashlib.sha256(r.read(out/'worker-permit.json')).hexdigest()
    assert permit['source_sha256']==ap['source_sha256'] and len(permit['source_sha256'])==6
    assert permit['parent_identity']==terminal['parent_identity']
    assert terminal['parent_identity']['pid']==launch['pid']
    assert terminal['parent_identity']['start_ticks']<=terminal['child_identity']['start_ticks']
    assert terminal['child_identity']['cgroup']==permit['worker_cgroup']==terminal['parent_identity']['cgroup']
    assert terminal['child_identity']['boot_id']==terminal['parent_identity']['boot_id']==launch['boot_id']==ap['boot_id']
    assert permit['gpu_uuid']==ap['queued_gpu_uuid']==launch['uuids'][0] and permit['physical_gpu']==0
    assert launch['cores']==[permit['cpu']] and permit['cpu']==ap['cpu']
    assert permit['output']==str(out/'result.json') and ap['output_directory']==str(out) and ap['queue_job_directory']==str(JOB)
    assert ap['schema']=='grpo31_resident_vjp_controller_root_delegation_v2' and ap['root_authorized_once'] is True
    assert ap['synthetic_only'] is True and ap['source_library_closure_approved'] is True
    start=datetime.fromisoformat(launch['started_utc']).timestamp();finish=datetime.fromisoformat(receipt['finished_utc']).timestamp()
    assert ap['issued_unix']<=start<ap['expires_unix'] and ap['expires_unix']-ap['issued_unix']<=600
    assert start<=permit['expires_unix']-180<=finish<permit['expires_unix']
    review=r.json(ap['independent_review']['path'],expected=ap['independent_review'])
    library=r.json(ap['library_authority']['path'],expected=ap['library_authority'])
    lease=r.json(ap['lease_authority']['path'],expected=ap['lease_authority'])
    limits=r.json(ap['limits_link']['path'],expected=ap['limits_link'])
    assert review['passed'] is True and review['blockers']==[] and review['source_sha256']==ap['source_sha256']
    assert library['passed'] is True and library['actual_optional_backend_closure_earned'] is False
    assert lease['passed'] is True and library['boot_id']==lease['boot_id']==ap['boot_id']
    assert lease['gpu_uuid']==permit['gpu_uuid'] and lease['cpu']==permit['cpu'] and lease['worker_cgroup']==permit['worker_cgroup']
    assert lease['expires_unix']>=permit['expires_unix'] and limits['limits']==ap['limits']
    assert permit['review_sha256']==ap['independent_review']['sha256']
    assert permit['library_authority_sha256']==ap['library_authority']['sha256']
    assert permit['lease_authority_sha256']==ap['lease_authority']['sha256']
    interpreter=r.json(library['interpreter_identity']['path'],expected=library['interpreter_identity'])
    native=r.json(library['reused_native_C_authority']['path'],expected=library['reused_native_C_authority'])
    assert interpreter['boot_id']==native['boot_id']==ap['boot_id'] and interpreter['path']==ap['interpreter']
    assert all(native[key]==library['libraries']['vllm_C'][key] for key in ('path','stat','sha256'))
    for path,sha in job['source_sha256'].items():
        assert Path(path).suffix in ('.py','.json')
        assert hashlib.sha256(r.read(path,'source' if path.endswith('.py') else 'metadata')).hexdigest()==sha
    files=list(out.iterdir());assert all(p.is_file() for p in files)
    actual_bytes=sum(p.stat().st_size for p in files)
    assert sum(p.stat().st_size for p in files if p.name!='terminal.json')==terminal['output_bytes_before_terminal']
    assert actual_bytes<=ap['limits']['output_bytes'] and (out/'worker.log').stat().st_size<=ap['limits']['log_bytes']
    controls=0
    for mutate in (lambda x:x['cases'][0]['input_vjp'].update(outliers=1),lambda x:x['cases'][0]['forward'].update(relative_l2=.02),
                   lambda x:x['cases'][1]['forward'].update(reference_relative_l2_spread=.001),lambda x:x.update(FP64_calls=1)):
        bad=json.loads(json.dumps(result));mutate(bad)
        try:numeric(bad)
        except AssertionError:controls+=1
        else:raise AssertionError('Invalid numerical metadata passed')
    summary=dict(schema='grpo31_native_resident_synthetic_independent_runtime_readout_v1',passed=True,
        job_label=LABEL,C0_seconds=receipt['wall_seconds'],controller_seconds=terminal['elapsed_seconds'],
        worker_seconds=result['elapsed_seconds'],rows=[1,2,6,64],cases=result['cases'],
        actual_native_forward_and_declared_input_VJP_qualified=True,FP64_calls=0,
        max_forward_relative_L2=max(x['forward']['relative_l2'] for x in result['cases']),
        max_input_VJP_relative_L2=max(x['input_vjp']['relative_l2'] for x in result['cases']),
        max_reference_relative_L2_spread=max(x[p]['reference_relative_l2_spread'] for x in result['cases'] for p in ('forward','input_vjp')),
        all_coordinate_outliers_zero=True,additional_peak_bytes=result['additional_peak_bytes'],
        live_parent_at_execution_record=terminal['parent_identity'],child_at_execution_record=terminal['child_identity'],
        source_AP_library_lease_permit_hash_and_recorded_identity_joins=True,
        actual_owned_group_cleanup_passed=True,current_live_owners_or_leases_queried=False,
        optional_backend_closure_earned=False,source_sha256=ap['source_sha256'],output_bytes=actual_bytes,
        corruption_controls=controls,actual_checkpoint_inverse_qualified=False,full_policy_gradient_qualified=False,
        optimizer_steps=0,full_cycle_qualified=False,training_quality_qualified=False,
        scope='Independent compact scalar/provenance audit of producer actual GPU checks; no operand recomputation, DSO or tensor reads',
        costs=dict(CPU=45,threads=1,RAM_limit_bytes=512*2**20,wall_limit_seconds=120,bytes=r.counts,reads=r.refs,
                   seconds=time.monotonic()-began,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    with (HERE/(P+'independent-runtime-v1.json')).open('x') as f:json.dump(summary,f,indent=2);f.write('\n')
    print(json.dumps({k:summary[k] for k in ('passed','C0_seconds','max_forward_relative_L2','max_input_VJP_relative_L2',
        'max_reference_relative_L2_spread','additional_peak_bytes','actual_owned_group_cleanup_passed')}))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--read',action='store_true');args=parser.parse_args()
    if not args.read:print('DEFAULT_OFF: compact retained metadata/source closure only')
    else:close()
