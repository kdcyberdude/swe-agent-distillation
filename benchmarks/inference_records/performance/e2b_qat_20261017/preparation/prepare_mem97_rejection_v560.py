"""Correct only audit admission; retain invalid-work evidence through a separate path."""
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
PREP=HERE/'native_prefill32768_mem97_fd_v550'
sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
from gpu_queue import validate


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    with path.open('x') as stream:stream.write(json.dumps(value,indent=2)+'\n')


if __name__=='__main__':
    bad=read(PREP/'closure_job_v553.json')
    assert not (ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/bad['label']).exists()
    assert read(PREP/'postrun_dispatch_v554.json')['enqueue_exit_code']==1
    wrapper=ROOT/'benchmarks/training_perf/inference_adk_qat_retention_run.py'
    positive=deepcopy(bad)
    positive.update(label='adk-e2b-qat-native-P32768-mem97-fd4096-closure-CPU-20261019-v558',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(wrapper),
            '--script',str(HERE/'retain_and_audit_v553.py'),'--output','{output}'])
    write(PREP/'audit_enqueue_rejection_v558.json',dict(original_manifest=str(PREP/'closure_job_v553.json'),
        original_manifest_sha256=sha(PREP/'closure_job_v553.json'),CPU_registered=False,
        reason='Preparation supplied a direct preparation script; queue requires a local training_perf entrypoint.',
        correction='Restore the existing pinned retention wrapper; original positive audit bytes and all guards unchanged.',
        positive_audit_source_sha256=sha(HERE/'retain_and_audit_v551.py')))
    positive['source_sha256'].update({str(wrapper):sha(wrapper),str(Path(__file__)):sha(Path(__file__)),
        str(PREP/'closure_job_v553.json'):sha(PREP/'closure_job_v553.json'),
        str(PREP/'audit_enqueue_rejection_v558.json'):sha(PREP/'audit_enqueue_rejection_v558.json')})
    validate(positive)
    write(PREP/'closure_job_v558.json',positive)
    original_path=HERE/'retain_and_audit_v551.py';original=original_path.read_text()
    source=original
    changes=[('closed_audit_v551.json','closed_rejection_v560.json'),
        ("assert fresh == measurement['step_work'] and fresh['valid']", "assert fresh == measurement['step_work'] and not fresh['valid'] and fresh['invalid_requests'] > 0"),
        ('valid_short_screen=not context_failures and not task_errors,','valid_short_screen=False,')]
    for before,after in changes:
        assert before in source and after not in source;source=source.replace(before,after)
    reference=(HERE/'retain_and_audit_v532.py').read_text()
    extra=reference[reference.index('    failures = []\n'):reference.index("    write(prep/'closed_rejection_v532.json', result)\n")]
    extra=extra.replace('retain_and_audit_v528.py','retain_and_audit_v551.py')
    anchor="    write(prep/'closed_rejection_v560.json', result)\n"
    assert source.count(anchor)==1;source=source.replace(anchor,extra+anchor)
    remove="    runpy.run_path(str(BASE/'preparation/retain_and_audit_v552.py'), run_name='__main__')\n"
    assert source.count(remove)==1;source=source.replace(remove,'')
    inverse=source.replace(extra,'').replace(anchor,anchor+remove)
    for before,after in reversed(changes):inverse=inverse.replace(after,before)
    assert inverse==original
    ast.parse(source)
    target=HERE/'retain_and_audit_v560.py'
    with target.open('x') as stream:stream.write(source)
    write(PREP/'rejection_derivation_v560.json',dict(passed=True,exact_inverse=True,
        original_positive_source=str(original_path),original_positive_sha256=sha(original_path),
        forensic_source=str(target),forensic_sha256=sha(target),
        scope='Separate expected-failure path requires invalid work and never runs positive per-GPU qualification. '
            'All source, native0.97/graph/descriptor, hardware/energy, context/error and retention gates remain. '
            'Original positive551/552/553 bytes are preserved; no invalid or recomputed work is added.'))
    negative=deepcopy(positive)
    negative.update(label='adk-e2b-qat-native-P32768-mem97-fd4096-rejection-CPU-20261019-v560',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(wrapper),'--script',str(target),'--output','{output}'],
        decision='Expected-failure forensic retention after invalid native memory97 work ledger. '
            'Keep all original positive work/error/quality gates unchanged and qualify no MFU. '
            'Verify exact invalid count by rank, native memory/graph/descriptor/hardware/source inputs, '
            'and retain every complete/partial attempt. No GPU, cleanup or relaxed positive audit.')
    gpu_job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/adk-e2b-qat-native-P32768-mem97-fd4096-20261019-v550'
    negative['source_sha256'].update({str(p):sha(p) for p in [target,
        PREP/'rejection_derivation_v560.json',PREP/'closure_job_v558.json',gpu_job/'worker/measurement.json']})
    validate(negative)
    write(PREP/'rejection_job_v560.json',negative)
    print(json.dumps(dict(positive_validated=True,negative_validated=True,
        positive_source_pins=len(positive['source_sha256']),negative_source_pins=len(negative['source_sha256']),
        original_positive_bytes_preserved=True)))
