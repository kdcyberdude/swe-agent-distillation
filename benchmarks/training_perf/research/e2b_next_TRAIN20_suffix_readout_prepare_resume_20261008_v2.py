"""Tiny metadata/source-only actual suffix CPU v2 packet preparation."""
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];sys.path.insert(0,str(HERE))
import e2b_next_TRAIN20_suffix_readout_resume_20261008_v2 as reader
require,sha=reader.require,reader.sha
STEM='e2b-next-TRAIN20-suffix-readout-'
OLD=HERE/(STEM+'actual-input-draft-resume-20261008-v1.json')
PREP=HERE/(STEM+'actual-input-draft-resume-20261008-v2.json')
MF=HERE/(STEM+'manifest-preparation-resume-20261008-v2.json')
PROOF=HERE/(STEM+'declared-runtime-source-proof-resume-20261008-v2.json')
GUIDE=HERE/(STEM+'root-admission-source-guide-resume-20261008-v2.json')
AP=HERE/(STEM+'admitted-plan-resume-20261008-v2.json')
OUTPUT=HERE/'e2b-next-TRAIN20-suffix-independent-readout-resume-20261008-result-v2.json'


def read(path):return json.loads(Path(path).read_text())


def ref(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))


def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def rejects(prep,actual):
    try:reader.declared_packet(prep,actual)
    except ValueError:return True
    return False


def prepare():
    began=time.monotonic();require(os.environ.get('CUDA_VISIBLE_DEVICES','')=='' and os.sched_getaffinity(0)=={44},'Bounded emptyCUDA CPU44 required')
    require(all(not p.exists() for p in (PREP,MF,PROOF,GUIDE)),'New immutable files required')
    draft=read(OLD); operation=draft['operation'];prep=read(operation['preparation']['path']);actual=read(operation['admitted_plan']['path'])
    job=Path(operation['job']);runtime_packet=read(job/'worker/prepared-packet.json')
    failed=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_next_TRAIN20_suffix_CPU_readout_resume_20261008_v1'
    receipt=read(failed/'receipt.json');log=(failed/'log.txt').read_text()
    require(receipt['exit_code']==1 and receipt['reason']=='completed' and 'Actual packet source map differs from actual closure' in log,
        'Exact first local reader failure required')
    require(reader.declared_packet(prep,actual) and actual['packet']==prep['packet'],'Exact original declared packet must pass')
    extra={p:h for p,h in actual['source_sha256'].items() if p not in actual['packet']['source_sha256']}
    require(len(extra)==3 and all(actual['source_sha256'].get(p)==h for p,h in actual['packet']['source_sha256'].items()),
        'Only actually declared outer root source additions expected')
    require(runtime_packet['source_sha256']==actual['source_sha256'],'Actual frozen GPU runtime source overlay differs')
    guards={}
    for name,key in [('policy','identity'),('protocol','summary_input_protocol'),('source_map','source_sha256')]:
        changed=copy.deepcopy(actual);changed['packet'][key]={};guards[name]=rejects(prep,changed)
    changed=copy.deepcopy(actual);pin=next(iter(prep['source_sha256']));changed['source_sha256'].pop(pin);guards['omitted_original_source']=rejects(prep,changed)
    changed=copy.deepcopy(actual);changed['source_sha256'][pin]='0'*64;guards['changed_original_source']=rejects(prep,changed)
    require(all(guards.values()),'Original packet/source negative fixtures must reject')
    before=reader.original.module_source()[0];after=reader.prepared().assess.__globals__
    require(after['admitted'].__globals__['_source_closed_packet'] is reader.declared_packet
        and after['WORKER']==Path(reader.original.worker.__file__),'Unique declared-packet seam and original GPU worker route required')
    proof=dict(status='STRICT_SUFFIX_DECLARED_RUNTIME_SOURCE_BINDING_PROOF_PASS',first_failed_CPU_receipt=ref(failed/'receipt.json'),
        first_failed_CPU_log=ref(failed/'log.txt'),failed_gate='Declared packet494pins compared against outer497pins',
        actual_declared_packet_equals_original_prepared_packet=True,actual_declared_source_count=len(actual['packet']['source_sha256']),
        actual_outer_source_count=len(actual['source_sha256']),actual_outer_only_source_pins=extra,
        actual_runtime_source_overlay_equals_outer_source_map=True,negative_fixtures=guards,
        original_episode_q_graph_reset_image_grader_cleanup_membership_source=ref(Path(reader.original.__file__)),
        original_semantic_source_sha256=hashlib.sha256(before.encode()).hexdigest(),
        repair_scope='Only admission packet comparison. Full archived outer source closure, exact runtime packet overlay and all original episode/q/graph/reset/image/grader/cleanup/membership gates remain.',
        actual_GPU_C0_is_not_qualification=True,new_attempts_not_replayed=True,
        CPU=dict(affinity=[44],math_threads=1,seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                 AS_cap_bytes=128*2**20,GPU_HTTP_framework_payload_calls=0))
    write(PROOF,proof)
    draft.update(reader=str(Path(reader.__file__).resolve()),reader_sha256=sha(reader.__file__),
        proposed_CPU_output=str(OUTPUT),hold_reason='Root CPU source admission of exact declared/runtime source comparison repair',
        source_sha256={**draft['source_sha256'],str(OLD):sha(OLD),str(Path(reader.__file__).resolve()):sha(reader.__file__),
            str(Path(__file__).resolve()):sha(__file__),str(PROOF):sha(PROOF),str(failed/'receipt.json'):sha(failed/'receipt.json'),str(failed/'log.txt'):sha(failed/'log.txt')})
    write(PREP,draft)
    mf=read(HERE/(STEM+'manifest-preparation-resume-20261008-v1.json'))
    mf.update(label='e2b_next_TRAIN20_suffix_CPU_readout_resume_20261008_v2',hold_reason=draft['hold_reason'],
        command=['/usr/bin/python3',draft['reader'],'--run','--plan',str(AP),'--output',str(OUTPUT)],
        source_sha256={**draft['source_sha256'],str(PREP):sha(PREP)})
    write(MF,mf)
    guide=dict(status='HELD_ROOT_SOURCE_ADMISSION_REQUIRED',preparation=ref(PREP),manifest_preparation=ref(MF),proof=ref(PROOF),
        proposed_CPU_admitted_plan=str(AP),existing_parent_output=str(OUTPUT),
        original_reader_entry='Exact reader self SHA/oneCPU/fresh output/all declared source pins; no AP filename hardcode and no AP selfpin.',
        root_AP_formula='Copy actual v2 draft; default_off=False, dispatch_admitted=True, hold_reason=None. AP source map adds v2 draft/MF/proof/root CPU review pins to unchanged draft source map. Never add AP own hash into AP.',
        root_MF_formula='Copy held v2 MF, default_off=False, dispatch_allowed=True, hold_reason=None. Source map equals final AP source map plus final AP path/SHA. No MF own pin.',
        actual_episode_and_payload_hashing='Admitted queued CPU reader only; preparation reads metadata/source only.',
        original110s_reader_2GiB_RAM_and150s_queue_resources_unchanged=True,GPU_HTTP_framework_or_episode_dispatch=False)
    write(GUIDE,guide)
    require(not any(name in sys.modules for name in ('torch','numpy','triton','safetensors')),'No framework imported')
    print(json.dumps(dict(preparation=ref(PREP),manifest=ref(MF),proof=ref(PROOF),guide=ref(GUIDE),CPU_seconds=time.monotonic()-began,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)))


if __name__=='__main__':prepare()
