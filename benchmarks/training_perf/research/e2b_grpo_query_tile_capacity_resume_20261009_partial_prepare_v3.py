"""CPU45 source-only v3 ordering proof and held admission; no retained payload reads."""
import ast
import copy
from datetime import datetime, timezone
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import struct
import subprocess
import sys
import tempfile
import textwrap
import time

import e2b_grpo_query_tile_capacity_resume_20261009_partial_readout_v3 as v3
from e2b_grpo_query_tile_capacity_resume_20261009_v1 import HERE, ROOT, POLICY, read, require, sha, write

STEM = 'e2b_grpo_query_tile_capacity_resume_20261009'
READER = HERE / (STEM + '_partial_readout_v3.py')
PREP = HERE / (STEM + '_partial_preparation_v3.json')
PROOF = HERE / (STEM + '_partial_source_proof_v3.json')
MF = HERE / (STEM + '_partial_CPU_manifest_preparation_v3.json')


def link(path):
    path = Path(path)
    require(path.suffix in ('.py', '.json') and path.stat().st_size <= 8 * 2**20, 'Small source/metadata only')
    return dict(path=str(path), sha256=sha(path))


class Vector(list):
    def __pow__(self, power):
        return Vector(value**power for value in self)


class Array:
    dtype = 'uint16'
    shape = (2, 2)

    def __init__(self, data):
        self.data = data

    def __getitem__(self, key):
        return self.data[key[0]][key[1]] if isinstance(key, tuple) else Vector(self.data[key])


def ordering_probe(before, after):
    def block(source):
        return textwrap.dedent(source[source.index('        arrays = {}'):source.index('        mismatch = 0')])
    with tempfile.TemporaryDirectory(prefix=STEM + '_tiny_ordering_v3_', dir=HERE) as directory:
        job = Path(directory)
        (job / 'worker').mkdir()
        refs = Array([[1., .5], [.25, .125]])
        fake_arrays, links = {}, []
        for arm, bits in (('current_native', 0x3f80), ('candidate', 0x3f7f)):
            path = job / 'worker' / (arm + '-Y-BF16.npy')
            path.write_bytes(b'x')  # Stand-in extent only; never a real payload or numerical fixture.
            fake_arrays[str(path)] = Array([[bits, 0x3f00], [0x3e80, 0x3e00]])
            links.append(dict(role=arm + '.Y', path=str(path), bytes=1, sha256=sha(path)))
        metric = dict(reference_RMS=.25, first32_strict_outliers=[dict(flat_row=0, feature=0)])
        class NP:
            uint16 = 'uint16'
            load = staticmethod(lambda path, **_: fake_arrays[str(path)])
            array = staticmethod(lambda value, **_: Vector(value))
            asarray = staticmethod(lambda value: Vector(value))
            sqrt = staticmethod(math.sqrt)
            mean = staticmethod(lambda value: sum(value) / len(value))
        def namespace():
            return dict(np=NP, name='Y', ref=refs, runtime=dict(retained_arrays=links, metrics={arm: {'Y': metric} for arm in ('current_native', 'candidate')}),
                        job=job, Path=Path, require=require, sha=sha, full_metric=lambda *_: copy.deepcopy(metric),
                        metrics={}, outliers={}, POLICY=POLICY,
                        rounding=lambda value: ([value[0]], [0x3f80], [.0078125]),
                        values=lambda value: [struct.unpack('<f', struct.pack('<I', int(bits) << 16))[0] for bits in value])
        old = namespace()
        try:
            exec(compile(block(before), 'actual-v2-loading-classification-block', 'exec'), old)
        except KeyError as error:
            require(error.args == ('candidate',), 'Expected original candidate-before-load KeyError')
        else:
            raise ValueError('Original source failed to reproduce ordering bug')
        corrected = namespace()
        exec(compile(block(after), 'actual-v3-loading-classification-block', 'exec'), corrected)
        require(set(corrected['arrays']) == set(corrected['metrics']) == set(corrected['outliers']) == {'current_native', 'candidate'}
                and all(len(corrected['outliers'][arm]['Y']) == 1 for arm in ('current_native', 'candidate')),
                'Both actual transformed arm classifications must execute')
        return dict(original_actual_block_KeyError='candidate', corrected_actual_block_both_arm_loads_and_classifications_pass=True,
                    arm_count=2, classifications=2, tiny_shapes=[2, 2], fake_stand_in_extents=True,
                    scope='Execution-order regression only; stand-in scalar helpers, no operation numerical qualification.')


def main():
    started = time.monotonic()
    require(os.sched_getaffinity(0) == {45} and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU45/empty CUDA required')
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    before, after = v3.source()
    ast.parse(after)
    execution = ordering_probe(before, after)
    old_prep_path = HERE / (STEM + '_partial_preparation_v2.json')
    prep = copy.deepcopy(read(old_prep_path))
    prep.update(preparation=str(PREP), reader=str(READER), reader_sha256=sha(READER), source_sha256={})
    positive = copy.deepcopy(prep)
    positive.update(default_off=False, dispatch_allowed=True, hold_reason=None,
                    root_source_admission=dict(path='/tmp/root-v3-review.json', sha256='1' * 64),
                    source_sha256={'/tmp/root-v3-review.json': '1' * 64})
    v3.original.protected(prep, positive)
    require(prep['numerical_policy'] == POLICY and prep['GPU_operation'] == read(old_prep_path)['GPU_operation'], 'Frozen policy/retained operation changed')
    default = subprocess.run([sys.executable, str(READER)], text=True, capture_output=True, check=True, timeout=10)
    require(json.loads(default.stdout) == dict(dispatch_allowed=False, GPU_framework_calls=0), 'Actual v3 default-off CLI changed')
    require(not any(name in sys.modules for name in ('numpy', 'torch', 'triton', 'safetensors')), 'Source-only ordering proof imported framework')
    cpu_job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / (STEM + '_partial_independent_CPU_v2')
    failed_receipt = read(cpu_job / 'receipt.json')
    require(failed_receipt['exit_code'] == 1 and not failed_receipt['timed_out'], 'Preserved CPU v2 C1 required')
    proof = dict(status='SPECIFIC_C1_PARTIAL_V3_SOURCE_ORDERING_READY_PENDING_ROOT_ADMISSION', created_utc=datetime.now(timezone.utc).isoformat(),
                 inherited_v2_reader=link(Path(v3.original.__file__)), reader=link(READER),
                 full_v2_run_source_inverse=True, single_seam=[v3.BEFORE, v3.AFTER], actual_block_ordering_regression=execution,
                 unchanged_numerical_policy=POLICY, unchanged_original_source_failure_tier=True, numerical_tolerance_relaxation=False,
                 inherited_lazy_metric_closure_proof=link(HERE / (STEM + '_partial_source_proof_v2.json')),
                 preserved_v2_CPU_failure_receipt=link(cpu_job / 'receipt.json'), payload_reads=0, framework_imports=0, GPU_calls=0, new_FP64_GEMMs=0,
                 CPU=dict(affinity=[45], math_threads=1, seconds=time.monotonic() - started,
                          peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024))
    write(PROOF, proof)
    sources = dict(read(old_prep_path)['source_sha256'])
    for path in (old_prep_path, READER, Path(__file__), PROOF,
                 HERE / (STEM + '_partial_CPU_admitted_plan_v2.json'), HERE / (STEM + '_partial_CPU_manifest_admitted_v2.json'),
                 cpu_job / 'receipt.json'):
        row = link(path)
        sources[row['path']] = row['sha256']
    prep['source_sha256'] = sources
    write(PREP, prep)
    manifest = read(HERE / (STEM + '_partial_CPU_manifest_preparation_v2.json'))
    manifest.update(label=STEM + '_partial_independent_CPU_v3',
                    command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(READER), '--run', '--plan',
                             str(HERE / (STEM + '_partial_CPU_admitted_plan_v3.json')), '--output', '{output}'],
                    source_sha256={**sources, str(PREP): sha(PREP)})
    spec = importlib.util.spec_from_file_location('_query128_partial_v3_queue_validate', HERE.parent / 'gpu_queue.py')
    queue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(queue)
    queue.validate(manifest, verify_sources=True)
    write(MF, manifest)
    print(json.dumps(dict(status='READY_HELD_SPECIFIC_C1_PARTIAL_V3', preparation=link(PREP), proof=link(PROOF), manifest=link(MF),
                         pins=len(sources), CPU_seconds=time.monotonic() - started)))


if __name__ == '__main__':
    main()
