"""Create-only CPU preparation of fresh dual-service/one-episode source packet."""
import ast
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import grpo31_genuine_service_resume_20261008 as service
d=service.d


def spec(path):return dict(path=str(Path(path).resolve()),sha256=d.sha(path))


def source_closure():
    seeds=[Path(__file__),HERE/'grpo31_genuine_supervisor_resume_20261008.py',
        HERE/'grpo31_genuine_episode_entry_resume_20261008.py',HERE/'grpo31_genuine_capture_resume_20261008.py',
        HERE/'grpo31_genuine_cpu_proof_resume_20261008.py',
        d.ADAPTERS/'fresh_grounded_K6_group_entry_v1.py',
        d.LAB/'orchestration/launch_fresh_grounded_K6_parent_v1.py']
    found={};pending=seeds;total=0
    directories=(HERE,d.ADAPTERS,d.LAB/'orchestration',d.ROOT/'benchmarks')
    while pending:
        path=pending.pop().resolve()
        if str(path) in found:continue
        raw=path.read_bytes();total+=len(raw)
        d.require(total<=64*2**20 and len(found)<1000,'Bounded local source graph')
        found[str(path)]=hashlib.sha256(raw).hexdigest()
        for node in ast.walk(ast.parse(raw)):
            names=([alias.name for alias in node.names] if isinstance(node,ast.Import)
                else [node.module] if isinstance(node,ast.ImportFrom) and node.module and not node.level else [])
            for name in names:
                for directory in directories:
                    path=directory/(name.replace('.','/')+'.py')
                    if path.is_file():pending.append(path);break
    found.update({str(d.ROOT/name):digest for name,digest in service.source_pins().items()})
    for path in (d.LAB/'configs/evaluation_contract_v2.json',d.ROOT/'benchmarks/task_ids.json',
        d.ROOT/'benchmarks/resum_task_splits.json',d.ROOT/'data/tasks.jsonl',d.ROOT/'data/snapshots/fastapi_14301.tgz',
        d.ROOT/'data/sandbox/setup.py',d.ROOT/'benchmarks/pin_fastapi.py',
        HERE/'grpo31-genuine-episode-resume-20261008-cpu-proof-v1.json',
        HERE/'grpo31-prefill-tokenids-resume-20261008-readout-result-v1.json'):
        found[str(path)]=d.sha(path)
    return found


def main():
    began=time.monotonic();proof=spec(HERE/'grpo31-genuine-episode-resume-20261008-cpu-proof-v2.json')
    d.require(d.read(proof['path'])['status']=='PASS' and d.read(proof['path'])['checks']==37,'Frozen prospective CPU proof required')
    earned=spec(HERE/'grpo31-prefill-tokenids-resume-20261008-readout-result-v1.json');r=d.read(earned['path'])
    d.require(r['neutral_request_native_head_qualified'] is True and r['original_episode_binding_eligible'] is False
        and r['genuine_episode_executed'] is False,'Retained neutral evidence is a prerequisite, never a live episode handle')
    pins=source_closure();previous=d.read(HERE/'grpo31-actor-gpu5-prefill-resume-20261008-source-packet-v1.json')
    now=datetime.now(timezone.utc).isoformat()
    packet=dict(schema='grpo31_genuine_BASE_source_packet_v1',created_utc=now,genuine_BASE_source_only=True,
        diagnostic_only=False,default_off=True,GPU_input_layout='none',optimizer_admission=False,K6_admission=False,
        full_cycle_admission=False,quality_admission=False,neutral_prerequisite=earned,
        retained_full_hash_receipt=previous['retained_full_hash_receipt'],PP1_geometry=previous['PP1_geometry'],
        source_sha256={str(Path(name).relative_to(d.ROOT)):digest for name,digest in pins.items()},
        original_density_thresholds=dict(mean_abs=.02,max_abs=.10),
        scope='Fresh unchanged BASE PP1 GPU5 and real frozen PP3 GPUs2/3/4, full original dual-scope/native-head/token/nonce/resident/density checks. One original1800s/60step/32768 attempt; all6rows retained, no optimizer/K6/fullcycle/performance/quality admission.')
    packetpath=d.PLAN;d.write(packetpath,packet)
    templates={}
    for name,role,identity,port in (('acting','actor','RESUMHEADPP1OCT08GEN1',8065),('summary','compactor','RESUMFROZENOCT08GEN1',8066)):
        path=HERE/f'grpo31-genuine-episode-resume-20261008-{name}-service-template-v1.json'
        m=service.build(role,identity,port,False);m['source_sha256'].update(packet['source_sha256'])
        m['source_sha256'][str(packetpath.relative_to(d.ROOT))]=d.sha(packetpath)
        # Runtime service rebuild deliberately uses the complete packet closure.
        d.write(path,m);templates[name]=spec(path)
    pins[str(packetpath)]=d.sha(packetpath)
    for value in templates.values():pins[value['path']]=value['sha256']
    preparation=dict(schema='grpo31_genuine_one_episode_preparation_v1',created_utc=now,default_off=True,dispatch_admitted=False,
        worker=spec(HERE/'grpo31_genuine_supervisor_resume_20261008.py'),CPU_proof=proof,source_packet=spec(packetpath),
        neutral_prerequisite=earned,service_templates=templates,episode_id='GRPO31GENUINEOCT08EP1',
        task=dict(task_number=5,instance_id='fastapi_14301',partition='train'),seeds=list(range(2026092900,2026092906)),
        bounded_attempt_index=0,resources=dict(gpus=[2,3,4,5],GPU6_excluded=True,CPU_threads=21,RAM_GiB=144,
            max_GPU_memory_MiB={'2':23000,'3':23000,'4':23000,'5':30000},external_timeout_seconds=3600,
            controller_seconds=3500,two_service_seconds=3300,service_hard_stop_seconds=30,
            original_episode_seconds=1800,episode_controller_seconds=2040,episode_hard_stop_seconds=120,Docker_cleanup_seconds=120),
        original_objective=dict(episode_timeout_seconds=1800,max_steps=60,combined_context_tokens=32768,
            max_output_tokens_per_call=2048,compaction_threshold=24576,rendered_memory_max_tokens=8192,
            safety_margin=256,group_size=6,retry_count=0,per_episode_optimizer_steps=0),
        decision='Resolve current full-cycle blocker with one fresh true acting+summary task episode, reward, source/sampler/native-density capture and owned closure. A learner-only projection/cache benchmark cannot resolve these dependencies.',
        verification='Fresh same-epoch32760P+8T capacity before episode; complete original task runner/grader/capture; independently verify all agent action native head values against immutable behavior q with unchanged mean.02/max.10 before any later learner admission. Other five attempts stay pending.',
        lifetime_policy='Prelaunch<=100s, both15s launch intervals+3300+30 stop within3460<3500<3600. Before episode require BOTH saved launches cover2040+15+120stop+120Docker+45service-drain. Every unknown/failed-cleanup child is observed without unverified signal until its launch-relative hard envelope, while inherited queue locks remain held.',
        runtime_prerequisites=['Fresh root source admission and exact inherited4UUID/global queue locks',
            'Both source templates/boot/stat/header pins and original argv match',
            'Real PP1all60 and three PP3resident20-layer zero-adapter workers with exact owner epoch/config',
            'Original bound Docker one-slot8GiB/2CPU source; scoped cleanup after episode process closure'],
        prospective_readout_required=True,optimizer_admission=False,K6_admission=False,full_cycle_admission=False,
        quality_admission=False,automatic_promotion=False,performance_qualified=False,source_sha256=pins)
    prep=HERE/'grpo31-genuine-episode-resume-20261008-preparation-v1.json';d.write(prep,preparation)
    manifest=dict(label='grpo31_genuine_one_episode_resume_20261008_v2',kind='diagnostic',gpus=[2,3,4,5],
        cpu_threads=21,max_ram_gib=144,timeout_seconds=3600,max_gpu_memory_mib={'2':23000,'3':23000,'4':23000,'5':30000},
        environment={},diagnostic_timing=True,root_authorized_once=True,
        command=['/usr/bin/python3',str(HERE/'grpo31_genuine_supervisor_resume_20261008.py'),'--run','--plan',
            str(HERE/'grpo31-genuine-episode-resume-20261008-admitted-plan-v2.json'),'--output','{output}'],
        source_sha256={**pins,str(prep):d.sha(prep)},default_off=True,dispatch_admitted=False,
        decision=preparation['decision'])
    path=HERE/'grpo31-genuine-episode-resume-20261008-manifest-preparation-v1.json';d.write(path,manifest)
    d.write(HERE/'grpo31-genuine-episode-resume-20261008-source-freeze-v1.json',dict(status='DEFAULT_OFF_SOURCE_PACKET_PREPARED_FOR_ROOT_REVIEW',
        preparation=spec(prep),manifest=spec(path),source_packet=spec(packetpath),CPU_proof=proof,
        worker=preparation['worker'],service_templates=templates,source_pins=len(pins),
        CPU_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        GPU_calls=0,framework_imports=0,service_launches=0,Docker_calls=0,episode_attempts=0,
        scope='Source/metadata only, no live dual-service or genuine episode qualification. Root must source-peer and seal prospective readout before launch.'))
    print(json.dumps(dict(preparation=spec(prep),manifest=spec(path),source_pins=len(pins),CPU_seconds=time.monotonic()-began)))


if __name__=='__main__':main()
