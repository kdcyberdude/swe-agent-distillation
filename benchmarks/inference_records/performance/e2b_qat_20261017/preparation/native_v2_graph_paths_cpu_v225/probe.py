"""Check actual native dispatch and attention-path predicates on capture metadata."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREP = HERE.parent
spec = importlib.util.spec_from_file_location('native_metadata_v218', PREP/'native_v2_graph_plan_cpu_v218/probe.py')
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
receipt = json.loads((PREP/'native_attention_source_v222/receipt.json').read_text())
source = Path(receipt['path'])
assert hashlib.sha256(source.read_bytes()).hexdigest() == receipt['sha256']
function = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'unified_attention')
selection = next(n for n in function.body if isinstance(n, ast.Assign)
    and any(isinstance(target, ast.Name) and target.id == 'use_3d' for target in n.targets))
selector = compile(ast.fix_missing_locations(ast.Module(body=[selection], type_ignores=[])),
                   '<checksum-pinned-native-attention-selector>', 'exec')


def path(query_len, requests, threshold, invariant):
    values = dict(seq_threshold_3D=threshold, num_par_softmax_segments=16,
        softmax_segm_output=True, softmax_segm_max=True, softmax_segm_expsum=True,
        max_seqlen_q=query_len, num_seqs=requests, is_batch_invariant=invariant)
    exec(selector, values)
    return values['use_3d']


if __name__ == '__main__':
    control, candidate = native.create(), native.create()
    piecewise = candidate._capture_descs[native.Mode.PIECEWISE]
    piecewise_objects = tuple(piecewise)
    native.promote_mixed_graphs(candidate, native.Mode.FULL, native.Mode.PIECEWISE)
    assert candidate._capture_descs[native.Mode.PIECEWISE] is piecewise
    assert all(a is b for a, b in zip(piecewise, piecewise_objects, strict=True))
    assert len(piecewise) == 35
    uniform = mixed = parity = 0
    for requests in range(1, 129):
        assert control.dispatch(requests, requests, 1, 0, max_query_len=1) == candidate.dispatch(requests, requests, 1, 0, max_query_len=1)
        uniform += 1
        patterns = [[1]*requests, [2]*requests]
        patterns += [[length]+[1]*(requests-1) for length in (2, 17, 41, 128)]
        for queries in patterns:
            tokens, maximum = sum(queries), max(queries)
            assert tokens <= 256
            before = control.dispatch(requests, tokens, None, 0, max_query_len=maximum)
            after = candidate.dispatch(requests, tokens, None, 0, max_query_len=maximum)
            assert before.cg_mode == native.Mode.PIECEWISE and after.cg_mode == native.Mode.FULL
            assert before.num_tokens == after.num_tokens
            assert (after.max_query_len == 1) == (maximum == 1)
            assert after.max_query_len >= maximum
            for threshold in (0, *native.sizes):
                for invariant in (False, True):
                    # Native metadata snaps the 3D threshold to a capture bin.
                    assert path(maximum, requests, threshold, invariant) == path(
                        after.max_query_len, after.num_reqs, threshold, invariant)
                    parity += 1
            mixed += 1
    for tokens in (257, 8192):
        assert control.dispatch(3, tokens, None, 0, max_query_len=tokens) == candidate.dispatch(3, tokens, None, 0, max_query_len=tokens)
    result = dict(passed=True, unchanged_uniform_dispatches=uniform, actual_native_mixed_cases=mixed,
        native_attention_path_parity_checks=parity, unchanged_large_fallbacks=2,
        original_piecewise_capture_objects_retained=len(piecewise), policy=candidate._mixed_full_policy, native_dispatch_source_sha256=hashlib.sha256(native.source.read_bytes()).hexdigest(),
        native_attention_source_sha256=receipt['sha256'],
        scope='Checksum-pinned native candidate builder/compatibility/dispatch and use_3d predicate only. '
        'One-query, uniform-two-query and uneven-prefill splits for1..128requests, all native capture-bin '
        'thresholds plus local0 and both invariance flags. No CUDA/framework/model import or GPU allocation. '
        'Scalar attention-path/padding/priority parity is not numerical output or physical replay qualification.')
    with (HERE/'completion.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
