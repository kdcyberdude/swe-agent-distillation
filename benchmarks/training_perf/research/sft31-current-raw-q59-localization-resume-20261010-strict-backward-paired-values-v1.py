"""Reuse the original single-pass comparator with strict runtime gate namespaces."""
import argparse
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import time

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-raw-q59-localization-resume-20261010-'
ORIGINAL = HERE / (PREFIX+'raw-fixture-paired-values-preparation-v1.py')
PREP = HERE / (PREFIX+'strict-backward-paired-values-preparation-v1.json')
AP = HERE / (PREFIX+'strict-backward-paired-values-admitted-plan-v1.json')
SEAMS = (
    ('"CLOSED_NATIVE_Q59_Q58_FIXTURE_ELIGIBLE"', '"CLOSED_STRICT_CONTROL_Q59_Q58_FIXTURE_RUNTIME_ELIGIBLE"'),
    ('"CLOSED_RAW_Q59_Q58_COUNTERPART_FIXTURE_ELIGIBLE_COMPARISON_HELD"', '"CLOSED_STRICT_CANDIDATE_Q59_Q58_FIXTURE_RUNTIME_ELIGIBLE"'),
    ('raw_meta = load(raw_gate["raw_metadata"])', 'raw_meta = load(raw_gate["metadata"])'),
)


def run(path, output):
    assert path.resolve() == AP and not output.exists() and os.sched_getaffinity(0) == {43}
    prep, plan = json.loads(PREP.read_text()), json.loads(path.read_text())
    assert prep['default_off'] and not plan['default_off'] and plan['root_authorized']
    assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == prep['reader_sha256']
    assert hashlib.sha256(ORIGINAL.read_bytes()).hexdigest() == prep['original_reader_sha256']
    resource.setrlimit(resource.RLIMIT_AS, (2*2**30,2*2**30))
    spec=importlib.util.spec_from_file_location('original_single_pass_strict_comparison',ORIGINAL)
    original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
    original.PREP=PREP
    source=inspect.getsource(original.values);changed=source
    for before,after in SEAMS:
        assert changed.count(before)==1
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==source
    namespace=dict(vars(original));exec(compile(changed,str(Path(__file__))+':private_gate_names_only','exec'),namespace)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('120s strict paired values')));signal.alarm(120)
    started=time.monotonic()
    result=namespace['values'](plan)
    result.update(CPU_readout_seconds=time.monotonic()-started,
        source_inverse=dict(whole_values_function_inverse=True,gate_namespace_seams=3,original_numerical_statistics_and_single_pass_hashing_unchanged=True),
        historical_native_self_audit_scope='Retained default-policy context only; no strict-native repeat distribution.',
        strict_scope='Same nested strict-backward policy for both fresh captures; exact boundary correspondence does not qualify absolute numerical accuracy, pilot quality or complete-training performance.')
    body=json.dumps(result,indent=2,allow_nan=False)+'\n';assert len(body)<2**20
    with output.open('x') as stream:stream.write(body)
    signal.alarm(0)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"default_off":true,"payload_framework_GPU_calls":0}')
    else:
        assert args.plan and args.output
        run(args.plan,args.output)
