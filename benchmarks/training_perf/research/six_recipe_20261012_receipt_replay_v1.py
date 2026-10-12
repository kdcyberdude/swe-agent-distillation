"""Default-off CPU replay of the exact retained native per-token receipt writer.

Run with uv, --no-project/--no-sync/--offline and an existing interpreter. Only
the source-pinned _write AST is compiled; actor modules are never imported.
"""
import argparse
import ast
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import statistics
import sys
import time
from types import SimpleNamespace

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
ACTOR = ROOT / 'grpo_workstation_lab/experiments/RESUMHEADPP1HEAD14C'
SOURCE = ROOT / 'grpo_workstation_lab/adapters/vllm30_capture_tap_v1.py'
SOURCE_SHA = 'e3697eece282ed8a27b8b4f10de703043b494a5f20869c48631110f1347e73f0'
DESTINATION = Path('/alex/gemma-swe-training-perf/six-recipe-receipt-replay-v1')
SAMPLE_SHA = {
    'current-head-raw-779737-7a354af35ae52c7a85be9186-0.json': '36650d82b37a5cbaf36b4a49f0c42c7f86949958bca08ad8f77f783c5c0acd77',
    'current-head-raw-779737-8716ffeb27953d5ddee90d99-0.json': '72abbc56e647569670906f876700445d5226273800be311344e000e980d00297',
    'worker-779737-7a354af35ae52c7a85be9186-0.json': '54784ba10d2e3c14b7611a1a1aafff9d16d1f8336be4939b6db28d7bebb19488',
    'worker-779737-8716ffeb27953d5ddee90d99-0.json': '80ec5edb7809cb111b224ccd2989aa240c57cf8438b9e7dba4f6d7393e6af923',
    'current-head-worker-779737-7a354af35ae52c7a85be9186-0.json': 'b6c2ae1c992edf9b392352c687fdebce2a2142e6cffee01ed72e9edbddc4a7de',
    'current-head-worker-779737-8716ffeb27953d5ddee90d99-0.json': '59c59b88bbd063279119d932e37eb33fff625783222070d939b52034aaf14402',
}
LABELS = {
    'Path': 'path', 'root.is_dir': 'directory_is_dir',
    'root.stat': 'directory_stat', 'hashlib.sha256': 'request_id_hash',
    'os.getpid': 'getpid', 'json.dumps': 'json_serialization',
    'os.open': 'open', 'os.fdopen': 'fdopen', 'output.write': 'write',
    'output.flush': 'flush', 'os.fsync': 'fsync',
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def evidence(path, expected=None, cap=262144):
    require(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= cap,
            'Bounded canonical retained input required')
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    require(expected is None or digest == expected, 'Retained source/sample hash')
    return raw, dict(path=str(path), bytes=len(raw), sha256=digest)


class Instrument(ast.NodeTransformer):
    def visit_Call(self, node):
        node = self.generic_visit(node)
        label = LABELS.get(ast.unparse(node.func))
        if label is None:
            return node
        return ast.copy_location(ast.Call(func=ast.Name(id='_measure', ctx=ast.Load()),
            args=[ast.Constant(label), node.func, *node.args], keywords=node.keywords), node)


class Undo(ast.NodeTransformer):
    def visit_Call(self, node):
        node = self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id == '_measure':
            return ast.copy_location(ast.Call(func=node.args[1], args=node.args[2:],
                                             keywords=node.keywords), node)
        return node


class TimedContext:
    def __init__(self, stream, stages):
        self.stream, self.stages = stream, stages

    def __enter__(self):
        return self.stream.__enter__()

    def __exit__(self, *args):
        started = time.perf_counter_ns()
        try:
            return self.stream.__exit__(*args)
        finally:
            self.stages.append(('context_close', (time.perf_counter_ns()-started)/1e6))


def distribution(values):
    return dict(count=len(values), total_ms=sum(values), median_ms=statistics.median(values),
                minimum_ms=min(values), maximum_ms=max(values))


def write_new(path, raw):
    require(len(raw) <= 65536, '64KiB evidence file cap')
    with path.open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def run(cpu):
    resource.setrlimit(resource.RLIMIT_AS, (256*2**20, 256*2**20))
    resource.setrlimit(resource.RLIMIT_CPU, (25, 25))
    resource.setrlimit(resource.RLIMIT_FSIZE, (65536, 65536))
    require(cpu in os.sched_getaffinity(0), 'Requested one CPU must be available')
    os.sched_setaffinity(0, {cpu})
    signal.alarm(25)
    started = time.monotonic()
    require(not DESTINATION.exists(), 'Fresh output directory only; no overwrite')
    source, source_ref = evidence(SOURCE, SOURCE_SHA)
    source_tree = ast.parse(source)
    fn = next(node for node in source_tree.body if isinstance(node, ast.FunctionDef) and node.name == '_write')
    original = ast.Module(body=[copy.deepcopy(fn)], type_ignores=[])
    instrumented = Instrument().visit(copy.deepcopy(original))
    restored = Undo().visit(copy.deepcopy(instrumented))
    require(ast.dump(restored, include_attributes=False) == ast.dump(original, include_attributes=False),
            'Entire original writer AST restored by removing timing calls')
    manifest, manifest_ref = evidence(ACTOR/'manifest.json',
        'd6c4ec2c2bbf2647d685dfbd51e5912ae9a147cfd07f400c97ef2f9b0d4cf975')
    imports, imports_ref = evidence(ACTOR/'imports/current-head-779737.json',
        '7d7d8c6bd370fa3a55f02cfb2fd681e4f80ede8ccd589f604dd91ad298774db9')
    source_key = str(SOURCE.relative_to(ROOT))
    require(all(json.loads(raw)['source_sha256'][source_key] == SOURCE_SHA
                for raw in (manifest, imports)), 'Manifest and worker source provenance')
    tap, tap_ref = evidence(ROOT/'grpo_workstation_lab/adapters/vllm30_v2_capture_tap_v2.py',
        'f4430d6c71cbd03272a130c8fee74258c504c6771a489747587f1d050ff43988')
    require(any(isinstance(node, ast.ImportFrom) and node.module == 'vllm30_capture_tap_v1'
                and any(item.name == '_write' and item.asname is None for item in node.names)
                for node in ast.parse(tap).body), 'Actual V2 tap imports original writer')
    samples = []
    for name, digest in SAMPLE_SHA.items():
        raw, sample_ref = evidence(ACTOR/'capture'/name, digest, cap=8192)
        row = json.loads(raw)
        require((json.dumps(row, sort_keys=True, allow_nan=False).encode()+b'\n') == raw,
                'Original exact serialized bytes reproduced')
        kind = name.split('-779737-')[0]
        require(row['position'] == 0 and row['pid'] == 779737, 'Unmodified retained token row')
        samples.append((kind, row, raw, sample_ref))
    require(len({row['native_request_id'] for _, row, _, _ in samples}) == 2,
            'Both original M2 native request identities')
    require(12*sum(len(raw) for _, _, raw, _ in samples)+65536 < 2**20,
            'Forecast new logical output below1MiB')
    DESTINATION.mkdir(mode=0o700)
    trials, stages = [], []

    def measure(label, function, *args, **kwargs):
        before = time.perf_counter_ns()
        result = function(*args, **kwargs)
        stages.append((label, (time.perf_counter_ns()-before)/1e6))
        return TimedContext(result, stages) if label == 'fdopen' else result

    for repetition in range(6):
        for mode in (('original', 'instrumented') if repetition % 2 == 0 else ('instrumented', 'original')):
            directory = DESTINATION/f'{repetition:02d}-{mode}'
            directory.mkdir(mode=0o700)
            namespace = dict(Path=Path, hashlib=hashlib, json=json, _measure=measure,
                os=SimpleNamespace(environ={'GRPO_LAB_CAPTURE_DIR': str(directory)},
                    getpid=os.getpid, open=os.open, fdopen=os.fdopen, fsync=os.fsync,
                    O_WRONLY=os.O_WRONLY, O_CREAT=os.O_CREAT, O_EXCL=os.O_EXCL))
            tree = instrumented if mode == 'instrumented' else original
            exec(compile(ast.fix_missing_locations(copy.deepcopy(tree)), str(SOURCE)+':CPU-only-writer', 'exec'), namespace)
            before = time.perf_counter_ns()
            for kind, row, expected, sample_ref in samples:
                name = namespace['_write'](kind, row['native_request_id'], row['position'], row)
                actual = (directory/name).read_bytes()
                require(actual == expected, 'Every output equals original sample bytes')
                require((directory/name).stat().st_mode & 0o777 == 0o600, 'Original private file mode')
            trials.append(dict(repetition=repetition, mode=mode,
                wall_ms=(time.perf_counter_ns()-before)/1e6, receipts=6, exact_bytes_equal=True))
    labels = sorted({label for label, _ in stages})
    summaries = {label: distribution([value for key, value in stages if key == label]) for label in labels}
    dominant = max(summaries, key=lambda label: summaries[label]['total_ms'])
    require(summaries['fsync']['count'] == 36, 'Exactly one original fsync per instrumented receipt')
    require(not any(name.startswith(('torch', 'vllm', 'transformers', 'numpy')) for name in sys.modules),
            'No model/framework/GPU module imports')
    result = dict(schema='six_recipe_actual_writer_CPU_replay_v1', status='CPU_REPLAY_PASS',
        created_utc=datetime.now(timezone.utc).isoformat(), source=source_ref, tap=tap_ref,
        manifest=manifest_ref, worker_imports=imports_ref,
        writer_function_sha256=hashlib.sha256(ast.get_source_segment(source.decode(), fn).encode()).hexdigest(),
        AST_timing_inverse_verified=True, samples=[sample_ref for _, _, _, sample_ref in samples],
        destination=str(DESTINATION), destination_filesystem='ext4 on /dev/nvme0n1p1, observed with findmnt',
        trials=trials, primitive_stage_ms=summaries, primitive_observed_dominant=dominant,
        original_batch_ms=distribution([row['wall_ms'] for row in trials if row['mode']=='original']),
        instrumented_batch_ms=distribution([row['wall_ms'] for row in trials if row['mode']=='instrumented']),
        exact_payload_equality_count=72, original_payload_pids_retained=779737,
        filename_pid_scope='New CPU writer PID; payload retains original actor PID. No new actor provenance claimed.',
        durability='Original O_EXCL0600/write/flush/file-fsync/context-close; inherited writer has no directory fsync.',
        CPU=cpu, CPU_affinity=sorted(os.sched_getaffinity(0)), peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        preparation_and_replay_wall_seconds=time.monotonic()-started,
        cost_limits=dict(wall_seconds=25, CPUs=1, virtual_memory_MiB=256, output_MiB=1),
        inference_speedup_qualified=False, actor_overhead_qualified=False, crash_durability_qualified=False,
        scope='Six retained position0 rows replayed6 times per mode on new NVMe. Primitive timings are CPU replay only; checks/readbacks included in batch wall. Concurrent GPU work and different filesystem prevent actor speed attribution.',
        next_test='Attribute the same primitive stages in a fresh admitted actor diagnostic; compare source-bound output placement without removing sync/ACK boundaries.')
    write_new(DESTINATION/'receipt.json', (json.dumps(result, indent=2, allow_nan=False)+'\n').encode())
    report = (f'Exact native writer CPU replay passed:72 byte-identical receipts.\n'
        f'Original six-receipt batch median {result["original_batch_ms"]["median_ms"]:.6f}ms; '
        f'instrumented {result["instrumented_batch_ms"]["median_ms"]:.6f}ms.\n'
        f'Dominant measured primitive:{dominant}, median {summaries[dominant]["median_ms"]:.6f}ms/receipt.\n'
        'New NVMe filesystem and concurrent GPU work differ from the original actor. '
        'No inference/GRPO speedup, ACK change or crash-durability qualification.\n')
    write_new(DESTINATION/'report.txt', report.encode())
    total_bytes = sum(path.stat().st_size for path in DESTINATION.rglob('*') if path.is_file())
    physical_bytes = sum(path.stat().st_blocks*512 for path in [DESTINATION, *DESTINATION.rglob('*')])
    require(total_bytes <= 2**20 and physical_bytes <= 2**20, 'Actual logical/allocated disk budget')
    signal.alarm(0)
    print(json.dumps(dict(status=result['status'], receipt=str(DESTINATION/'receipt.json'),
        dominant=dominant, original_batch_median_ms=result['original_batch_ms']['median_ms'],
        replay_and_preparation_seconds=result['preparation_and_replay_wall_seconds'],
        logical_output_bytes=total_bytes, allocated_output_bytes=physical_bytes, peak_RSS_KiB=result['peak_RSS_KiB'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--cpu', type=int, default=42)
    args = parser.parse_args()
    if args.run:
        run(args.cpu)
    else:
        print('DEFAULT_OFF_NO_ACTOR_NO_GPU_NO_OUTPUT')
