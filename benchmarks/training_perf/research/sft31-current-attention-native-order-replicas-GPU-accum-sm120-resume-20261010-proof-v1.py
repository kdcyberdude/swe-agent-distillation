"""Source/card and small actual SM89 prerequisite proof; no framework or payload."""
import copy
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-attention-native-order-replicas-GPU-accum-sm120-resume-20261010-'
OLD = 'sft31-current-attention-native-order-replicas-GPU-accum-resume-20261010-'


def reference(path):
    body = path.read_bytes()
    assert len(body) <= 4 * 2**20
    return dict(path=str(path), bytes=len(body), sha256=hashlib.sha256(body).hexdigest())


def actual_prerequisite():
    close_ref = reference(HERE / (OLD + 'closed-readout-v1.json'))
    close = json.loads(Path(close_ref['path']).read_text())
    return dict(root_closed_readout=close_ref, receipt=close['actual_receipt'],
        scalar=close['actual_scalar_report'], AP=close['AP'], MF=close['MF'])


def main():
    began = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
    signal.alarm(30)
    path = HERE / (PREFIX + 'worker-v1.py')
    spec = importlib.util.spec_from_file_location('actual_SM120_card_wrapper_proof', path)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    old = json.loads(worker.SM89_PREP.read_text())
    plan = {**old, 'SM89_prerequisite': actual_prerequisite(),
        'GPU': dict(index=0, UUID='GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4', capability=[12, 0])}
    assert worker.SM89_gate(plan) is True
    failures = []
    try:
        worker.SM89_gate({**plan, 'SM89_prerequisite': {k: None for k in plan['SM89_prerequisite']}})
    except ValueError:
        failures.append('unbound_SM89_prerequisite')
    else:
        raise AssertionError('Missing actual closure accepted')
    wrong = copy.deepcopy(plan)
    wrong['SM89_prerequisite']['scalar']['sha256'] = '0' * 64
    try:
        worker.SM89_gate(wrong)
    except ValueError:
        failures.append('wrong_SM89_scalar_pin')
    else:
        raise AssertionError('Wrong actual scalar pin accepted')
    # An ephemeral failed scalar exercises the numerical-decision gate; the
    # real retained report and source/fixture bytes remain untouched.
    actual_small = worker.small_pinned
    def failed_metric(ref):
        value = actual_small(ref)
        if ref == plan['SM89_prerequisite']['scalar']:
            value['cases'][1]['variants'][1]['metrics']['gK']['CPU_accumulator_pair_diagnostic']['passed'] = False
        return value
    worker.small_pinned = failed_metric
    try:
        try:
            worker.SM89_gate(plan)
        except ValueError:
            failures.append('failed_actual_pair_decision')
        else:
            raise AssertionError('Failed numerical gate accepted')
    finally:
        worker.small_pinned = actual_small
    fake_plan = dict(job_label='held_R32_SM120', source_sha256={'/held/source': 'sourceSHA'},
        root_command=['/held/python', str(path), '--run', '--plan', str(worker.AP), '--output', '{output}'])
    output = HERE.parents[2] / 'benchmarks/results/training_perf/gpu_queue/jobs' / fake_plan['job_label'] / 'worker'
    job = dict(label=fake_plan['job_label'], kind='diagnostic', diagnostic_timing=True, gpus=[0],
        cpu_threads=1, worker_threads=1, max_ram_gib=4, timeout_seconds=120,
        max_gpu_memory_mib={'0': 4096}, max_artifact_bytes=64*2**20, command=fake_plan['root_command'],
        source_sha256={**fake_plan['source_sha256'], str(worker.PREP): 'PREP_SHA', str(worker.AP): 'AP_SHA'})
    saved_sha = worker.base.scaffold.sha
    worker.base.scaffold.sha = lambda p: 'PREP_SHA' if p == worker.PREP else 'AP_SHA'
    try:
        assert worker.queue_contract(fake_plan, worker.AP, output, job)[-1] == str(output)
        try:
            worker.queue_contract(fake_plan, worker.AP, output, {**job, 'gpus': [3]})
        except ValueError:
            failures.append('wrong_physical_GPU3')
        else:
            raise AssertionError('Old card accepted')
    finally:
        worker.base.scaffold.sha = saved_sha
    inspect.signature(worker.admission).bind(worker.AP, output, prepared_job=job)
    inspect.signature(worker.base.owned_backend).bind(None, 'cpu')
    inspect.signature(worker.base.owned_backend).bind(None, 'gpu')
    strict = worker.base.original.original_load(Path(old['strict_helper']['path']), 'proof_only_actual_strict_helper')
    inspect.signature(strict.Scope).bind(None, None, 0, 'control')
    inspect.signature(strict.Scope.finish).bind(None, True)
    inspect.signature(strict.Scope.set_step).bind(None, 1, 0, 'a'*64, 'b'*64, 417)
    command = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, timeout=10)
    assert command.returncode == 0 and json.loads(command.stdout)['framework_GPU_calls'] == 0
    result = dict(schema='R32_GPU_accumulation_SM120_card_source_actual_SM89_gate_proof_v1',
        source_proof_passed=True, card_inverses=worker.CARD_INVERSES, actual_SM89_small_metadata_gate_passed=True,
        actual_SM89_prerequisite=plan['SM89_prerequisite'], negative_gates_rejected=failures,
        actual_runner_strict_helper_signature_bindings=True, default_off_actual_CLI_passed=True,
        candidate_sources_unchanged=[reference(Path(old[k]['path'])) for k in ('control_candidate_source','candidate_source')],
        framework_GPU_real_tensor_payload_reads=0, SM120_runtime_CUDA_fixture_eligible=False,
        qualification={k:False for k in ('numerical','pilot','performance','hardware_limit')},
        wall_seconds=time.monotonic()-began,
        scope='Actual source/card guards and small closed SM89 metadata only. No reference/fixture hash, Torch/CUDA install or SM120 result is claimed.')
    (HERE / (PREFIX + 'proof-v1.json')).write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ('source_proof_passed','actual_SM89_small_metadata_gate_passed','wall_seconds')}))

if __name__ == '__main__':
    main()
