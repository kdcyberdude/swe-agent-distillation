"""Execute the actual new retained-input checks with framework-free scalar fakes."""
import ast
import copy
import datetime
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-packed-frozen-owner-resume-20261009-'


def require(value, message):
    if not value:
        raise ValueError(message)


def main():
    started = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))
    signal.alarm(90)
    worker = HERE / (PREFIX + 'one-gate-operation-v2.py')
    upstream = HERE / (PREFIX + 'one-gate-preparation-v1.json')
    header_review = HERE / (PREFIX + 'one-gate-header-join-review-v2.json')
    plan = json.loads(upstream.read_text())['operation_packet']
    joins = json.loads(header_review.read_text())['header_joins']
    for case, join in plan['retained_X_Y_joins'].items():
        join['X_key'] = joins[case]['proven_source_alias_X_key']
        join['source_gO_key'] = join['prefix'] + '.gO'
        join['source_gI_key'] = join['prefix'] + '.gI'
    tree = ast.parse(worker.read_text())
    loop = next(n for n in ast.walk(tree) if isinstance(n, ast.For)
                and any(isinstance(q, ast.Name) and q.id == 'source_gO'
                        for q in ast.walk(n)))
    code = compile(ast.fix_missing_locations(ast.Module(body=[loop], type_ignores=[])),
                   str(worker) + ':actual_retained_join_loop', 'exec')

    class Tensor:
        def __init__(self, shape, payload, witness=''):
            self.shape, self.payload, self.witness = shape, payload, witness
            self.dtype = 'BF16'

        def view(self, dtype):
            require(dtype == 'U8', 'Actual check requires represented byte view')
            return self.payload

    arrays, fixture = {}, {}
    for case, join in plan['retained_X_Y_joins'].items():
        tokens = plan['case_shapes'][case][0]
        arrays[join['source_array']] = {
            join['X_key']: Tensor(join['X_shape'], b'X', join['X_sha256']),
            join['source_gO_key']: Tensor((1, tokens, 21504), b'original-gO'),
            join['source_gI_key']: Tensor((1, tokens, 5376), b'original-gI')}
        fixture[case + '.gO'] = Tensor((1, tokens, 21504), b'original-gO')
        fixture[case + '.gI'] = Tensor((1, tokens, 5376), b'original-gI')

    def execute(test_plan, test_arrays):
        class Reader:
            def __init__(self, path):
                self.values = test_arrays[path]

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def get_tensor(self, key):
                return self.values[key]
        scope = dict(plan=test_plan, retained={}, fixture=fixture, require=require,
                     torch=SimpleNamespace(bfloat16='BF16', uint8='U8', equal=lambda a, b: a == b),
                     safe_open=lambda path, **_args: Reader(path),
                     tensor_sha=lambda value: value.witness)
        exec(code, scope)
        require(set(scope['retained']) == set(plan['cases']), 'Both cases actually checked')

    execute(plan, arrays)
    checks = {'actual_V2_retained_loop_valid_full_and_tail': True}
    for case in plan['cases']:
        for change in ('missing_X_key', 'wrong_X_shape', 'wrong_X_dtype', 'wrong_X_hash',
                       'changed_source_gO_bytes', 'changed_source_gI_bytes'):
            altered_plan, altered_arrays = copy.deepcopy(plan), copy.deepcopy(arrays)
            join = altered_plan['retained_X_Y_joins'][case]
            values = altered_arrays[join['source_array']]
            if change == 'missing_X_key':
                join['X_key'] = join['prefix'] + '.X'
            elif change == 'wrong_X_shape':
                values[join['X_key']].shape = (1, 1, 5376)
            elif change == 'wrong_X_dtype':
                values[join['X_key']].dtype = 'F32'
            elif change == 'wrong_X_hash':
                values[join['X_key']].witness = 'changed'
            else:
                suffix = 'source_gO_key' if 'gO' in change else 'source_gI_key'
                values[join[suffix]].payload = b'changed'
            try:
                execute(altered_plan, altered_arrays)
            except (KeyError, ValueError):
                checks[case + '_' + change + '_rejected'] = True
            else:
                raise AssertionError('Actual retained-input guard accepted ' + case + ':' + change)
    for variable in ('control_Y_sha256', 'candidate_Y_sha256'):
        gate = next(n for n in ast.walk(tree) if isinstance(n, ast.Expr)
                    and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name)
                    and n.value.func.id == 'require'
                    and any(isinstance(q, ast.Name) and q.id == variable for q in ast.walk(n)))
        gate_code = compile(ast.fix_missing_locations(ast.Module(body=[gate], type_ignores=[])),
                            str(worker) + ':actual_native_Y_hash_witness_gate', 'exec')
        scope = dict(plan=plan, case='full1024', require=require)
        scope[variable] = plan['retained_X_Y_joins']['full1024']['Y_sha256']
        exec(gate_code, scope)
        scope[variable] = 'altered'
        try:
            exec(gate_code, scope)
        except ValueError:
            checks[variable + '_changed_witness_rejected'] = True
        else:
            raise AssertionError('Changed native-Y witness accepted')
    require(not {'torch', 'transformers', 'triton', 'safetensors'} & set(sys.modules),
            'Framework must not be imported')
    paths = [Path(__file__), worker, upstream, header_review]
    result = dict(schema='actual_V2_retained_loop_frameworkfree_source_proof',
                  verified_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  checks=checks, source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                               for p in paths},
                  scope='Actual V2 retained join loop and Y hash gates with tiny metadata/byte fakes. '
                        'No tensor payload/numerical/reference/backend/framework/GPU proof.',
                  elapsed_seconds=time.monotonic()-started,
                  CPU_affinity=sorted(os.sched_getaffinity(0)), AS_limit_bytes=512 << 20,
                  max_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (HERE / (PREFIX + 'one-gate-source-proof-v2.json')).write_text(json.dumps(result, indent=2) + '\n')
    signal.alarm(0)
    print(json.dumps({'checks_passed': len(checks), 'elapsed_seconds': result['elapsed_seconds']}))


if __name__ == '__main__':
    main()
