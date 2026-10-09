"""Source-only normalization proof and held actual partial-reader CPU packet."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time

import e2b_next_TRAIN20_partial_readout_source_overlay_resume_20261008_v1 as reader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
read = lambda p:json.loads(Path(p).read_text())
ref = lambda p:dict(path=str(Path(p).absolute()),sha256=reader.sha(p))


def write(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')


def main():
    assert os.sched_getaffinity(0) == {44} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
    began = time.monotonic();resource.setrlimit(resource.RLIMIT_AS,(128*2**20,128*2**20))
    prep_path = HERE/'e2b-next-TRAIN20-resume-20261008-preparation-v2.json'
    ap_path = HERE/'e2b-next-TRAIN20-resume-20261008-admitted-plan-v2.json'
    prep,ap = read(prep_path),read(ap_path)
    reader.require(reader.source_closed_packet(prep,ap),'Exact actual source overlay must pass')
    added = {p:h for p,h in ap['packet']['source_sha256'].items() if p not in prep['packet']['source_sha256']}
    reader.require(len(added) == 3,'Exact observed three source additions')
    checks = ['actual_packet_non_source_fields_exact','prepared_and_actual_source_maps_closed','all_prepared_pins_preserved']
    def rejected(name,trial):
        try:reader.require(reader.source_closed_packet(prep,trial),'Protected collector-only contract changed: packet')
        except ValueError:checks.append(name);return
        raise ValueError('Required packet rejection absent: '+name)
    for key in ('initial_adapter','optimization_protocol','learner_sequence_max','seeds','rollout_budget'):
        trial = copy.deepcopy(ap);trial['packet'][key] = 'CPU-NEGATIVE-FIXTURE'
        rejected('changed_'+key+'_rejected',trial)
    trial = copy.deepcopy(ap);trial['packet']['identity']['arithmetic_mode'] += '_CHANGED';rejected('changed_arithmetic_rejected',trial)
    trial = copy.deepcopy(ap);trial['packet']['source_sha256'].pop(next(iter(added)));rejected('packet_overlay_omission_rejected',trial)
    trial = copy.deepcopy(ap);pin = next(iter(prep['source_sha256']));trial['source_sha256'][pin] = trial['packet']['source_sha256'][pin] = '0'*64
    rejected('altered_prepared_pin_rejected',trial)
    trial = copy.deepcopy(ap);trial['source_sha256'].pop(pin);trial['packet']['source_sha256'].pop(pin);rejected('omitted_prepared_pin_rejected',trial)
    before,after,old,new = reader.admitted_source()
    reader.require(after.replace(new,old) == before,'All other admission/resource/archive/argv/receipt checks unchanged')
    runtime = reader.prepared()
    reader.require(runtime.assess.__globals__['admitted'].__globals__['_source_closed_packet'] is reader.source_closed_packet
        and runtime.main.__globals__['__file__'] == str(Path(reader.__file__).resolve()),'Actual reader CLI/admission hook bound')
    checks += ['whole_native_admission_inverse','original_episode_q_graph_reset_image_cleanup_assess_reused','actual_new_entry_bound']
    proof_path = HERE/'e2b-next-TRAIN20-partial-readout-source-overlay-CPU-proof-resume-20261008-v1.json'
    proof = dict(status='PROSPECTIVE_SOURCE_CLOSED_PACKET_READER_CPU_PASS',checks=checks,checks_passed=len(checks),
        actual_GPU_preparation=ref(prep_path),actual_GPU_plan=ref(ap_path),exact_source_overlay=added,
        worker=ref(reader.__file__),prepare_source=ref(__file__),frozen_reader=ref(reader.original.__file__),
        frozen_admission_basis=ref(reader.admission_basis.__file__),whole_original_admission_inverse_except_source_map=True,
        original_episode_q_graph_reset_image_cleanup_and_grade_guards_unchanged=True,
        original_actual_C1_remains_retained=True,episode_or_numeric_or_archive_hashes=0,
        all6_qualification_or_semantic_waiver=False,GPU_HTTP_Docker_framework_calls=0,
        CPU=dict(affinity=[44],math_threads=1,AS_bytes=128*2**20,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,seconds=time.monotonic()-began))
    reader.require(proof['CPU']['peak_RSS_bytes'] <= 128*2**20 and proof['CPU']['seconds'] < 120
        and all(n not in sys.modules for n in ('torch','numpy','pynvml')),'Bounded source-only proof')
    write(proof_path,proof)
    draft_source = HERE/'e2b-next-TRAIN20-partial-readout-actual-input-draft-resume-20261008-v1.json'
    draft = read(draft_source)
    reader.require(draft['default_off'] is True and draft['dispatch_admitted'] is False,'Original actual binding draft held')
    draft.update(reader=str(Path(reader.__file__)),reader_sha256=reader.sha(reader.__file__),
        source_overlay_CPU_proof=ref(proof_path),frozen_original_reader=ref(reader.original.__file__),
        proposed_CPU_output=str(HERE/'e2b-next-TRAIN20-partial-readout-source-overlay-resume-20261008-result-v1.json'))
    failed_job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_next_TRAIN20_partial_CPU_readout_resume_20261008_v1'
    reader.require(read(failed_job/'receipt.json')['exit_code'] == 1,'First failed CPU job retained')
    for path in (Path(reader.__file__),Path(__file__),proof_path,draft_source,failed_job/'receipt.json'):
        draft['source_sha256'][str(path)] = reader.sha(path)
    draft_path = HERE/'e2b-next-TRAIN20-partial-readout-source-overlay-actual-input-draft-resume-20261008-v1.json'
    write(draft_path,draft)
    manifest = dict(label='e2b_next_TRAIN20_partial_source_overlay_CPU_resume_20261008_v1',kind='cpu',gpus=[],
        command=[str(ROOT/'benchmarks/.venv/bin/python'),draft['reader'],'--run','--plan',
            str(HERE/'e2b-next-TRAIN20-partial-readout-source-overlay-admitted-plan-resume-20261008-v1.json'),'--output','{output}/readout-result.json'],
        cpu_threads=1,worker_threads=1,max_gpu_memory_mib={},max_ram_gib=2,timeout_seconds=150,environment={},
        default_off=True,dispatch_allowed=False,hold_reason='Root actual-source-overlay/CPU/resource admission required',
        decision='Recheck actual TRAIN20 C1 with only exact declared packet-source closure normalization. Run every original archive/resource/root/argv/receipt/episode/q/graph/reset/image/cleanup/grade guard; require earned0/1 before suffix use. Keep2 indeterminate and all6 false.',
        source_sha256={**draft['source_sha256'],str(draft_path):reader.sha(draft_path)})
    module_spec = importlib.util.spec_from_file_location('_TRAIN20_source_overlay_CPU_queue',HERE.parent/'gpu_queue.py')
    queue = importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(queue);queue.validate(manifest,verify_sources=False)
    manifest_path = HERE/'e2b-next-TRAIN20-partial-readout-source-overlay-manifest-preparation-resume-20261008-v1.json'
    write(manifest_path,manifest)
    print(json.dumps(dict(status='HELD_SOURCE_OVERLAY_PARTIAL_CPU_READY',draft=ref(draft_path),manifest=ref(manifest_path),proof=ref(proof_path),
        reader=ref(reader.__file__),checks_passed=len(checks),source_pins=len(draft['source_sha256']),peak_RSS_bytes=proof['CPU']['peak_RSS_bytes'])))


if __name__ == '__main__':main()
