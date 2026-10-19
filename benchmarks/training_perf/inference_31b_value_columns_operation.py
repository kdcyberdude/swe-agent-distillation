"""Actual31B operation gate: independent value columns must match native bits."""
import argparse
import ast
import hashlib
import inspect
import json
from pathlib import Path

import inference_31b_attention_operation as parent
import inference_31b_value_columns as columns
import inference_adk_qat_attention_probe as launch


def operation(builder,parts):
    source=inspect.getsource(parent.worker)
    replacements=(('from inference_31b_query5_segments import build','build = _column_builder'),
        ("'segments16'",f"'columns{parts}'"),
        ('if count != 5: passed &= all(identical.values())','passed &= all(identical.values())'))
    changed=source
    for before,after in replacements:
        assert before in changed;changed=changed.replace(before,after)
    restored=changed
    for before,after in reversed(replacements):restored=restored.replace(after,before)
    assert ast.dump(ast.parse(restored))==ast.dump(ast.parse(source))
    tree=ast.parse(changed)
    scopes=[n for n in ast.walk(tree) if isinstance(n,ast.keyword) and n.arg=='scope']
    assert len(scopes)==1
    scopes[0].value=ast.Constant(value=(f'Actual31B represented BF16 native2D versus{parts}independent value-column parts. '
        'Native full-width QK, causal masks, KV loop and softmax reductions stay; V/output columns split. '
        'Require native BF16 byte identity for ALL cases, original FP64 gates, exactq1-4fallback, '
        'actual serving interleaved KV/scales and eager/graph gates before timings. No model-quality/MFU claim.'))
    namespace=parent.worker.__globals__.copy();namespace['_column_builder']=builder
    exec(compile(ast.fix_missing_locations(tree),'<native-actual31B-value-column-operation>','exec'),namespace)
    return namespace['worker']


def worker(capture,reference,output,parts):
    candidates=[]
    def build(native):
        candidate=columns.build(native,parts);candidates.append(candidate);return candidate
    try:operation(build,parts)(capture,reference,output)
    finally:
        if output.exists():
            rows=[dict(selected=c.value_columns_router.selected,fallback=c.value_columns_router.fallback,
                compiled_kernels=list(c.value_columns_router.compiled.values()),
                native_kernel_source_sha256=hashlib.sha256(c.value_columns_router.native.src.encode()).hexdigest(),
                candidate_kernel_source_sha256=hashlib.sha256(c.value_columns_router.candidate.src.encode()).hexdigest(),
                candidate_kernel_cache_key=c.value_columns_router.candidate.cache_key) for c in candidates]
            (output/'value_columns_route.json').write_text(json.dumps(dict(parts=parts,routes=rows),indent=2)+'\n')


def run(spec,output):
    source=inspect.getsource(launch.run)
    before="'/code/' + script, '--worker', '--capture', '/capture',"
    after="'/code/' + script, '--worker', '--parts', str(spec['value_parts']), '--capture', '/capture',"
    assert source.count(before)==1;changed=source.replace(before,after)
    assert ast.dump(ast.parse(changed.replace(after,before)))==ast.dump(ast.parse(source))
    namespace=launch.run.__globals__.copy()
    exec(compile(changed,inspect.getsourcefile(launch.run),'exec'),namespace)
    return namespace['run'](spec,output,worker_script=Path(__file__).name)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--worker',action='store_true')
    parser.add_argument('--parts',type=int,choices=(2,4));parser.add_argument('--spec',type=Path)
    parser.add_argument('--capture',type=Path);parser.add_argument('--reference',type=Path)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if args.worker:worker(args.capture,args.reference,args.output,args.parts)
    else:run(json.loads(args.spec.read_text()),args.output)
