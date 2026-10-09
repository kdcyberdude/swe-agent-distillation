"""Create-only full-prefill packet/template/default-off plans, CPU only."""
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import grpo31_actor_gpu5_prefill_service_resume_20261008 as service
import grpo31_actor_gpu5_prefill_readout_resume_20261008 as reader
d=service.d


def spec(path):
    path=Path(path).resolve()
    return dict(path=str(path),sha256=d.sha(path))


def main():
    began=time.monotonic()
    os.sched_setaffinity(0,{46,47})
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    stem='grpo31-actor-gpu5-prefill-resume-20261008'
    paths={k:HERE/(stem+'-'+v+'-v1.json') for k,v in (
        ('packet','source-packet'),('template','service-template'),('preparation','preparation'),
        ('manifest','manifest-preparation'),('readout','readout-preparation'),('freeze','source-freeze'))}
    d.require(all(not p.exists() for p in paths.values()),'Create-only preparation files')
    created=datetime.now(timezone.utc).isoformat()
    packet=copy.deepcopy(d.read(HERE/'grpo31-actor-gpu5-resume-20261008-source-packet-v1.json'))
    packet.update(schema='grpo31_gpu5_prefill_actor_source_packet_v1',created_utc=created,
        scope='Distinct current-boot GPU5 PP1/TP1 startup, original V2 full-prefill32760P+8T capacity, unchanged neutral raw sampler/current-head transport and exact owned closure. Not balanced-decode speed or a genuine task episode, reward, group, learner/update, export/restore, resident synchronization, throughput, quality or physical-limit admission.',
        failed_balanced_phase_retained=spec(HERE/'grpo31-actor-gpu5-resume-20261008-failure-analysis-v1.json'),
        distinct_capacity_geometry=dict(input_tokens=32760,output_tokens=8,combined_tokens=32768,
            original_request_and_allocator_observer='single5090_capacity_numeric_v2.py',
            balanced16384P16384T_qualification=False),
        controller_interpreter=dict(executable='/usr/bin/python3',version='3.12.3',
            pidfd_open_callable_required=True,pidfd_send_signal_callable_required=True,
            service_model_interpreter_unchanged=str(d.ROOT/'benchmarks/.venv/bin/python')))
    packet['source_sha256']=service.source_pins()
    d.write(paths['packet'],packet)
    template=service.build('actor','RESUMHEADPP1OCT08GPU5PF1',8055,False)
    d.require(template['model_witness']==packet['current_model_witness'],'Current boot/stat/header identity changed')
    d.require(template['resource_request']['physical_gpu_indices']==[5]
        and template['actor_argv']==service.prior.build.__globals__['d'].recipe('actor',template['id'],8055),
        'Original exact native PP1 recipe')
    d.write(paths['template'],template)
    prep=copy.deepcopy(d.read(HERE/'grpo31-actor-gpu5-resume-20261008-preparation-v2.json'))
    prep.pop('never_launched_v1_lineage')
    prep.update(schema='grpo31_gpu5_prefill_actor_phase_preparation_v1',created_utc=created,
        worker=spec(HERE/'grpo31_actor_gpu5_prefill_phase_resume_20261008.py'),
        source_packet=spec(paths['packet']),service_template=spec(paths['template']),
        CPU_proof=spec(HERE/(stem+'-cpu-proof-v1.json')),
        decision='Resolve the distinct current-source originalV2 full-prefill32760P+8T capacity and neutral native-head epoch dependency on GPU5. Preserve failed balanced16384P+16384T proof; no cap increase, automatic repeat, balanced-decode speed or full-cycle claim.',
        failed_balanced_phase_retained=packet['failed_balanced_phase_retained'],
        controller_interpreter=packet['controller_interpreter'],
        capacity_geometry=packet['distinct_capacity_geometry'])
    caps=prep['phase_caps_seconds']
    caps['full_prefill_capacity_child']=caps.pop('balanced_capacity_child')
    caps['full_prefill_HTTP']=caps.pop('balanced_HTTP')
    prep['protocol']=[line.replace('balanced16384P+16384T','full-prefill32760P+8T') for line in prep['protocol']]
    prep['protocol'].insert(0,'Before any service launch, controller must be exact systemPython3.12.3 with callable os.pidfd_open and signal.pidfd_send_signal; model/service remains original benchmarks/.venv.')
    pins={str(d.ROOT/name):digest for name,digest in template['source_sha256'].items()}
    for name in ('grpo31_actor_gpu5_prefill_readout_resume_20261008.py',
        'grpo31_actor_gpu5_readout_v3_resume_20261008.py','grpo31_actor_gpu5_readout_v2_resume_20261008.py',
        'grpo31_actor_gpu5_readout_resume_20261008.py','grpo31_actor_gpu5_prefill_cpu_proof_resume_20261008.py',
        'grpo31_actor_gpu5_prefill_prepare_resume_20261008.py'):
        path=HERE/name;pins[str(path)]=d.sha(path)
    for p in (paths['packet'],paths['template'],HERE/(stem+'-cpu-proof-v1.json'),
        HERE/'grpo31-actor-gpu5-resume-20261008-failure-analysis-v1.json'):
        pins[str(p)]=d.sha(p)
    for row in d.read(HERE/(stem+'-cpu-proof-v1.json'))['reused_frozen_checks']:
        pins[row['path']]=row['sha256']
    prep['source_sha256']=pins
    d.write(paths['preparation'],prep)
    manifest=copy.deepcopy(d.read(HERE/'grpo31-actor-gpu5-resume-20261008-manifest-preparation-v2.json'))
    admitted=HERE/(stem+'-admitted-plan-v2.json')
    manifest.update(label='grpo31_actor_gpu5_prefill_phase_resume_20261008_v2',
        command=['/usr/bin/python3',prep['worker']['path'],'--run','--plan',str(admitted),'--output','{output}'],
        decision=prep['decision'],source_sha256={**pins,str(paths['preparation']):d.sha(paths['preparation'])})
    d.write(paths['manifest'],manifest)
    cpu=copy.deepcopy(d.read(HERE/'grpo31-actor-gpu5-readout-resume-20261008-preparation-v3.json'))
    for key in ('frozen_v1_lineage','frozen_v2_lineage','manifest_dispatch_extension'):cpu.pop(key)
    cpu.update(created_utc=created,reader=spec(HERE/'grpo31_actor_gpu5_prefill_readout_resume_20261008.py'),
        CPU_proof=prep['CPU_proof'],GPU_preparation=spec(paths['preparation']),
        GPU_manifest_preparation=spec(paths['manifest']),
        GPU_admitted_plan=dict(path=str(admitted),sha256=None),
        GPU_manifest=dict(path=str(HERE/(stem+'-manifest-v2.json')),sha256=None),
        job=str(d.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/manifest['label']),
        future_GPU_pin_binding='Default-off until root binds exact new admitted-plan-v2 and manifest-v2 SHA metadata, retains all preparation fields, and appends source admission. No future actor payload has been read.',
        manifest_dispatch_extension=dict(extra_keys=['dispatch_allowed'],required_value=True),
        controller_interpreter=prep['controller_interpreter'],
        failed_balanced_phase_retained=prep['failed_balanced_phase_retained'])
    cpu['prospective_gates']=[line.replace('16384+16384','32760+8 full-prefill') for line in cpu['prospective_gates']]
    cpu['prospective_gates'].insert(1,'Actual controller witness exact /usr/bin/python3 version3.12.3 and both pidfd functions callable; service/model interpreter remains original.')
    cpu['scope']=packet['scope']+' Original density thresholds unchanged; capacity geometry does not qualify balanced decode.'
    cpu['source_sha256']={**manifest['source_sha256'],str(paths['manifest']):d.sha(paths['manifest'])}
    d.write(paths['readout'],cpu)
    d.require(not any(name in sys.modules for name in ('torch','triton','transformers','vllm','numpy')),'No framework import')
    frozen=[p for p in paths.values() if p!=paths['freeze']]
    frozen.extend(HERE/name for name in ('grpo31_actor_gpu5_prefill_core_resume_20261008.py',
        'grpo31_actor_gpu5_prefill_service_resume_20261008.py','grpo31_actor_gpu5_prefill_phase_resume_20261008.py',
        'grpo31_actor_gpu5_prefill_readout_resume_20261008.py','grpo31_actor_gpu5_prefill_cpu_proof_resume_20261008.py',
        'grpo31_actor_gpu5_prefill_prepare_resume_20261008.py','grpo31_actor_gpu5_prefill_site_resume_20261008/sitecustomize.py',
        stem+'-cpu-proof-v1.json'))
    record=dict(schema='grpo31_gpu5_prefill_source_preparation_freeze_v1',status='DEFAULT_OFF_SOURCE_PACKET_READY',
        created_utc=created,source_sha256={str(p):d.sha(p) for p in frozen},
        GPU_calls=0,service_launches=0,actual_future_outcome_reads=0,framework_imports=0,
        model_payload_reads=0,model_header_bytes_read=template['model_witness']['header_bytes_read'],
        wall_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        CPU_affinity=sorted(os.sched_getaffinity(0)),GPU_source_pin_count=len(manifest['source_sha256']))
    d.write(paths['freeze'],record)
    print(json.dumps(dict(status=record['status'],wall_seconds=record['wall_seconds'],pins=record['GPU_source_pin_count'],
        artifacts={k:spec(p) for k,p in paths.items()})))


if __name__=='__main__':main()
