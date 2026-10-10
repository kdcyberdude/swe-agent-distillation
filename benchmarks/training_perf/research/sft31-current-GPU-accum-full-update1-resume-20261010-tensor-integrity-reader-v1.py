"""One fresh saved-state integrity pass; default off, no framework imports."""
import argparse
import ast
import datetime
import hashlib
import importlib.abc
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
import types

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-GPU-accum-full-update1-resume-20261010-'
PROVIDER = HERE / 'sft31-current-replica-original6-training-resume-20261010-runtime-reader-v2.py'
COST = dict(CPU=45, math_threads=1, RAM_bytes=512*2**20, wall_seconds=120,
            metadata_source_bytes=128*2**20, payload_hard_bytes=512*2**20,
            stream_chunk_bytes=2**20, report_bytes=2*2**20, GPU_calls=0)

class NoFramework(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch', 'triton', 'numpy', 'cupy'):
            raise RuntimeError('Framework forbidden during saved-state integrity')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--root-review', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"tensor_payload_bytes":0,"GPU_calls":0}')
        return
    assert args.root_review and args.output and not args.output.exists()
    assert os.sched_getaffinity(0) == {45} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'))
    sys.meta_path.insert(0, NoFramework())
    resource.setrlimit(resource.RLIMIT_AS, (COST['RAM_bytes'], COST['RAM_bytes']))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Integrity120s')))
    signal.alarm(COST['wall_seconds']); began = time.monotonic()
    review = json.loads(args.root_review.read_text())
    assert review['source_review_passed'] and review['cost'] == COST
    assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == review['reader']['sha256']
    data = PROVIDER.read_bytes()
    assert hashlib.sha256(data).hexdigest() == review['provider']['sha256']
    base = types.ModuleType('unchanged_integrity_provider'); base.__file__ = str(PROVIDER)
    exec(compile(data, str(PROVIDER), 'exec'), base.__dict__)
    budget = base.Budget(source=COST['metadata_source_bytes'], payload=COST['payload_hard_bytes'])
    budget.count(len(data) + Path(__file__).stat().st_size + args.root_review.stat().st_size)
    proposal, proposal_pin = base.pin_json(review['proposal']['path'], budget)
    assert proposal_pin == review['proposal']
    closure, pin = base.pin_json(review['metadata_closure']['path'], budget)
    assert pin == review['metadata_closure'] and closure['runtime_metadata_closure_passed']
    assert proposal['logical_payload_bytes'] == 351104240 and len(proposal['files']) == 7
    tree = ast.parse(data)
    source = {n.name: ast.get_source_segment(data.decode(), n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    original = source['validate_state']; old = 'actual["scalar"] == 6'; new = 'actual["scalar"] == 1'
    assert original.count(old) == 1
    scope = dict(base.__dict__)
    exec(compile(original.replace(old, new), __file__ + ':expected_step1_only', 'exec'), scope)
    original = source['stream_file']
    old = '                nonfinite += sum((value & mask) == mask for value in words)'
    new = old + '\n                if name.endswith("_exp_avg_sq"):\n                    sign = 1 << (8 * width - 1)\n                    require(all(not (word & sign) or (word & (sign - 1)) == 0 for word in words), "Nonnegative second moments: " + name)'
    assert original.count(old) == 1
    exec(compile(original.replace(old, new), __file__ + ':integer_second_moment_check', 'exec'), scope)
    stream, validate = scope['stream_file'], scope['validate_state']
    records, metadata_pins = [], []
    result = dict(schema='GPU_accum_update1_single_pass_tensor_integrity_v1',
                  qualification=closure['qualification'], old_R32_state_byte_equivalence=None,
                  source_provider=review['provider'], metadata_closure=review['metadata_closure'])
    try:
        files = [Path(row['path']) for row in proposal['files']]
        assert sum(p.stat().st_size for p in files) == proposal['logical_payload_bytes']
        terminal = stream(files[0], budget)
        geometry = {name: item['shape'] for name, item in terminal['tensors'].items()}
        assert terminal['tensor_count'] == 220 and all(v['dtype'] == 'BF16' for v in terminal['tensors'].values())
        joined = {name: hashlib.sha256() for name in geometry}
        names = None
        for rank, path in enumerate(files[1:]):
            metadata, pin = base.pin_json(path.with_suffix('.json'), budget); metadata_pins.append(pin)
            if names is None: names = metadata['parameter_names']
            assert set(names) == set(geometry)
            record = stream(path, budget, {f'parameter_{i}': joined[name] for i, name in enumerate(names)})
            validate(record, metadata, names, geometry, rank)
            records.append(record)
        assert budget.payload_bytes == proposal['logical_payload_bytes']
        assert all(joined[name].hexdigest() == terminal['tensors'][name]['represented_sha256'] for name in names)
        result.update(status='CLOSED_GPU_ACCUM_UPDATE1_FINITE_ADAM1_AND_TERMINAL_SHARDS_PASS_ALL_QUALIFICATION_HELD',
                      tensor_integrity_passed=True, fresh_terminal=terminal, fresh_rank_states=records,
                      all1320_Adam_step_scalars_exactly1=True, all_Adam_second_moments_nonnegative=True,
                      terminal_matches_ordered_six_local_parameter_shards=True,
                      single_full_payload_pass=True, metadata_pins=metadata_pins)
    except BaseException as error:
        result.update(status='GPU_ACCUM_UPDATE1_TENSOR_INTEGRITY_HELD', tensor_integrity_passed=False,
                      failure=dict(type=type(error).__name__, message=str(error)))
    finally:
        signal.alarm(0)
    result.update(created_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  CPU_seconds=time.monotonic()-began, logical_payload_bytes=budget.payload_bytes,
                  logical_source_metadata_bytes=budget.source_bytes, cost=COST,
                  scope='Fresh finite/state integrity and internal terminal-shard correspondence only; numerical, pilot, controlled speed, sustained use and hardware bounds remain held.')
    body = json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n'
    assert len(body.encode()) <= COST['report_bytes']
    with args.output.open('x') as stream_out: stream_out.write(body)
    print(json.dumps({k: result[k] for k in ('status', 'CPU_seconds', 'logical_payload_bytes', 'tensor_integrity_passed')}))
    if not result['tensor_integrity_passed']: raise SystemExit(1)

if __name__ == '__main__':
    main()
