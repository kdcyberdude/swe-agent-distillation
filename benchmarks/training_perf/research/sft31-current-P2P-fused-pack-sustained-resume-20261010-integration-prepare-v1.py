"""Source/metadata-only preparation; never admits, queues or dispatches."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


worker = load(HERE / (PREFIX + 'worker-v1.py'), 'source_only_packet_worker')
require = worker.require


def ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


ACTUAL = {
    'runtime': dict(path=str(HERE / (worker.CB + 'learner-runtime-readout-v1.json')), bytes=365224,
                    sha256='41fd585a3636edb15fb95fb0494d77ab176b9d3f0c7e3a1cae8fc403b933bf30'),
    'finite': dict(path=str(HERE / (worker.CB + 'learner-finite-readout-v1.json')), bytes=1265984,
                   sha256='60c24def86d956e7e622c0fe1bf06f88bcb95d550004aa30100f7b9d7c343cdc')}


def build(mode, proof=None):
    require(mode in worker.PREPS, 'Only bounded integration or held sustained packet')
    plan = worker.read(HERE / (worker.TP + f'preparation-{mode}-v3.json'))
    cb = worker.read(HERE / (worker.CB + 'prepare-v1.json'))
    cbap_path = HERE / (worker.CB + 'admitted-v1.json')
    cbap = worker.read(cbap_path)
    require(plan['default_off'] and not plan['dispatch_allowed'] and cbap['default_off'] is False,
            'Frozen preparation and separately admitted exact combined prerequisite')
    for name, expected in ACTUAL.items(): require(ref(expected['path']) == expected, 'Exact current combined metadata: ' + name)
    for key in ('centered_attention', 'attention_prerequisites', 'fused_attention', 'fused_attention_prerequisites',
                'two_buffer_prefetch', 'prefetch_prerequisites', 'combined_prerequisites', 'raw_resident'):
        plan[key] = deepcopy(cb[key])
    plan['combined_actual_prerequisites'] = deepcopy(ACTUAL)
    plan['declared_earned_field_changes'] = sorted(worker.EARNED_FIELD_CHANGES)
    label = 'sft31_current_P2P_fused_pack_' + mode + '_resume_20261010_v1'
    durations = dict(rank_seconds=240, child_seconds=270, controller_seconds=285, queue_seconds=300) if mode == 'integration' else dict(rank_seconds=940, child_seconds=970, controller_seconds=990, queue_seconds=1000)
    plan.update(schema='default_off_continuous_combined_original_six_batch_v1',
        prepared_utc=datetime.now(timezone.utc).isoformat(), job_label=label,
        default_off=True, dispatch_allowed=False,
        status='SOURCE_PREPARED_ACTUAL_ADAM6_AND_ALL_QUALIFICATION_HELD',
        scope='Original six-batch corpus, original warm/reset, genuine continuous Adam1..N; exact frozen GF math and forward P2P raw owner with TP loop/common clock.',
        decision='Six-original-batch genuine Adam1..6 owner/fit/finite screen before sustained600s' if mode == 'integration' else 'First coordinated complete update after600 productive seconds, weighted actual useful FLOPs; held on fresh combined Adam6 gate',
        hold_reason='Independent root exact-source review, fresh original admission/UUID/leases/queue validation and actual integration Adam6 finite gate required; no dispatch from preparation.',
        budget={**plan['budget'], **durations, 'worker_seconds': durations['rank_seconds']})
    plan['qualification_policy']['quality'] = worker.QUALITY_DECLARATION
    plan['resource_proposal'].update(rank_alarm_seconds=durations['rank_seconds'], whole_child_seconds=durations['child_seconds'],
        controller_seconds=durations['controller_seconds'], queue_hard_seconds=durations['queue_seconds'],
        CPU_affinity=list(range(24)), ordering='Exclusive physical0-5; original warm/reset; same six frozen batches and original Adam state continue without per-update reset. All control/check/stall time counted.')
    plan['expected_dynamic_counts'] = worker.counts(6) if mode == 'integration' else {
        'formula': 'worker.counts(actualN), N<=512; no step-count selection to force MFU',
        'phase_entries': '2*(N+1)', 'raw_gathers_and_byte_checks': '119+118*N',
        'async_gathers': '59*(N+1)', 'manual_regions': '180*(N+1)', 'packing_calls_each': '3360*(N+1)'}
    plan['source_check'] = dict(passed=proof is not None, actual_CUDA_eligible=False,
        actual_new_AP_admission_executed=False,
        original_current_rendered_sha256='7202210bceea98bd0ef3c137ce4f948e2dedb8e014f40ef06037f7048b056a7b',
        executed_training_source_sha256='c1f300403fc648ef63862db5c3a912d5adffbf1912a718d119b4ae07a65e499e',
        proof=proof, original_structured_reset_checks_reused=28,
        fresh_actual_Adam6_required=True, tensor_payload_reads=0)
    plan['source_preparation_verification'] = dict(source_only=True, proof=proof,
        framework_imports=0, GPU_calls=0, actual_new_AP_admission_executed=False,
        tensor_payload_bytes_read=0, source_archives_read=0)
    command = [str(worker.ROOT / 'benchmarks/.venv/bin/python'), str(HERE / (PREFIX + 'controller-v1.py')),
               '--run', '--plan', str(worker.APS[mode]), '--output', '{output}']
    plan['future_queue_schema'].update(label=label, command=command, timeout_seconds=durations['queue_seconds'],
        environment={'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}, decision=plan['decision'],
        default_off=True, dispatch_allowed=False,
        held_on='Actual combined Adam6/source/runtime/fit/finite closure' if mode == 'sustained' else 'Fresh root exact-source admission and availability')
    plan['held_commands']['controller'] = command
    plan['held_commands']['child'] = [str(worker.ROOT / 'benchmarks/.venv/bin/torchrun'), '--standalone', '--nproc-per-node=6', '--',
        str(worker.ENTRY), '--run', '--plan', str(worker.APS[mode]), '--mode', 'candidate', '--output', '{child_output}']
    plan['root_binding'].update(AP_path=str(worker.APS[mode]),
        MF_path=str(HERE / (PREFIX + f'queue-manifest-{mode}-v1.json')),
        concrete_output=str(worker.ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / label / 'worker'))
    plan['root_binding']['root_review_fields']['combined_actual_prerequisites'] = deepcopy(ACTUAL)
    plan['root_binding']['required'] = 'Fresh independent review of this continuous provider; actual untouched MLP and combined prerequisite admissions; exact AP/MF/source/current six UUID and ancestor leases; root queue validation. Sustained also requires pinned actual six-update finite closure.'
    plan['root_binding']['AP_exact_source_registry'] = 'AP=PREP with only default/dispatch/hold/source and five reviewed private switch admissions; add root_source_admission ref. AP sources=PREP sources+PREP pin+root review pin.'
    registry = dict(plan['source_sha256'])
    for name, digest in cbap['source_sha256'].items():
        require(name not in registry or registry[name] == digest, 'Immutable source union collision: ' + name)
        registry[name] = digest
    for path in (cbap_path, HERE / (worker.TP + 'worker-v3.py'), HERE / (worker.TP + 'installer-v1.py'),
                 HERE / (worker.TP + 'candidate-v1.py'), HERE / (worker.CB + 'worker-v1.py'),
                 HERE / (worker.CB + 'controller-v1.py')):
        item = ref(path); registry[item['path']] = item['sha256']
    for item in ACTUAL.values(): registry[item['path']] = item['sha256']
    for path in sorted(HERE.glob(PREFIX + '*')):
        if path.suffix in ('.py', '.md') or path.name.endswith('proof-v1.json'):
            item = ref(path); registry[item['path']] = item['sha256']
    plan['source_sha256'] = registry
    require(plan['endpoint_updates'] == {'candidate': 512} and plan['sustained_runtime']['max_updates'] == 512,
            'Original coordinated elapsed-time loop and bounded512 cap')
    require(plan['sustained_runtime']['productive_seconds_max'] == (240 if mode == 'integration' else 900)
            and plan['sustained_runtime']['productive_seconds_min'] == (None if mode == 'integration' else 600),
            'Bounded full common productive interval')
    return plan


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--prepare', action='store_true'); args = parser.parse_args()
    if not args.prepare: print('{"default_off":true,"GPU_calls":0}'); return
    proof_path = HERE / (PREFIX + 'proof-v1.json')
    proof = worker.read(proof_path)
    require(proof['passed'] is True and all(proof['gates'].values()) and proof['framework_imports'] == proof['GPU_calls'] == 0,
            'Completed narrow actual callable CPU proof required')
    for mode, path in worker.PREPS.items():
        worker.write(path, build(mode, ref(proof_path)))
    print(json.dumps(dict(default_off=True, dispatch_allowed=False, packets=[str(p) for p in worker.PREPS.values()])))


if __name__ == '__main__': main()
