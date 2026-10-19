"""Freeze one independent native repeat per architecture after the V226 mismatch."""
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
BASE = HERE.parents[1]
PRIOR = HERE.parent/'mixed_full_native_v226'
RUNTIME = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_native_graph_repeat_v230')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2)+'\n')


if __name__ == '__main__':
    closed = read(PRIOR/'closed_audit.json')
    assert not closed['passed']
    write(HERE/'prospective_contract.json', dict(
        decision='V226 records identical cold dispatch-shape counts between control/candidate: '
            '8192 and4000 token eager-prefill batches plus original uniform FULL decode only. '
            'No new mixed graph runs in the mismatching cold call. Its native5090 control changes '
            'fromV223 to the prior candidate answer; its native4090 control changes too. '
            'Run one predeclared independent native repeat per architecture with the same current '
            'phase function, original9 requests and native worker extension. Do not retry until equality.',
        cost='One physicalGPU0/SM120 orGPU2/SM89 per job,4CPU/22GiB Docker/24GiB queue RAM,240s whole-job bound. '
            'No HTTP, tools, reference fix, verifier data or performance measurement.',
        cheaper_evidence='Six CPU guard tests pass. Retained bytes establish an observed difference between '
            'native controls but cannot isolate repeatability under the identical current phase function.',
        success='Valid collection and original model/input/mode/native graph-policy preservation. '
            'Explicitly report all nine equalities, including failures. Valid collection is not an '
            'equality pass, task-accuracy result, candidate promotion or relaxed quality margin.',
        failed_prior=closed))
    RUNTIME.mkdir(exist_ok=False)
    inputs = RUNTIME/'input'
    inputs.mkdir()
    prior_spec = read(PRIOR/'sm120_spec.json')
    shutil.copyfile(Path(prior_spec['capture'])/'prompt.json', inputs/'prompt.json')
    for gpu, arch in ((0, 'sm120'), (2, 'sm89')):
        original = read(PRIOR/f'{arch}_spec.json')
        pins = dict(original['source_sha256'])
        assert all(sha(Path(path)) == digest for path, digest in pins.items())
        reference = RUNTIME/f'reference_{arch}'
        reference.mkdir()
        baseline = BASE/f'runs_mixed_full_native_{arch}_v226/phases/control/phase.json'
        shutil.copyfile(baseline, reference/'baseline.json')
        settings = read(Path(original['reference'])/'witness.json')
        assert sha(inputs/'prompt.json') == settings['requests_sha256']
        settings['baseline_sha256'] = sha(baseline)
        write(reference/'witness.json', settings)
        write(HERE/f'{arch}_witness.json', settings)
        sources = [Path(__file__), HERE/'prospective_contract.json', HERE/f'{arch}_witness.json',
            PRIOR/'closed_audit.json', baseline, reference/'baseline.json', reference/'witness.json',
            inputs/'prompt.json', ROOT/'benchmarks/training_perf/inference_adk_qat_graph_repeat.py',
            ROOT/'benchmarks/training_perf/test_inference_adk_qat_graph_repeat.py']
        pins.update({str(path): sha(path) for path in sources})
        spec = dict(gpu=gpu, model=original['model'], capture=str(inputs), reference=str(reference),
            work=str(RUNTIME/f'work_{arch}'), container=f'gemma-native-graph-repeat-{arch}-v230', source_sha256=pins)
        write(HERE/f'{arch}_spec.json', spec)
        job = dict(label=f'adk-e2b-qat-native-graph-repeat-{arch}-20261018-v230', kind='diagnostic',
            gpus=[gpu], cpu_threads=4, worker_threads=4, max_ram_gib=24, timeout_seconds=240,
            max_gpu_memory_mib={str(gpu): 30500 if gpu == 0 else 23500},
            command=[str(ROOT/'benchmarks/.venv/bin/python'),
                str(ROOT/'benchmarks/training_perf/inference_adk_qat_graph_repeat.py'),
                '--spec', str(HERE/f'{arch}_spec.json'), '--output', '{output}'],
            source_sha256={path: digest for path, digest in pins.items() if Path(path).is_relative_to(ROOT)},
            decision=read(HERE/'prospective_contract.json')['decision'])
        job['source_sha256'][str(HERE/f'{arch}_spec.json')] = sha(HERE/f'{arch}_spec.json')
        write(HERE/f'{arch}_job.json', job)
        print(job['label'])
