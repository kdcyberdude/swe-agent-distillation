"""Prepare independent resource/binding/retention checks for the offline W8 compile."""
import ast
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREP=HERE/'global_attention_M32_W8_v628'


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__=='__main__':
    original=HERE/'global_attention_M16_K16_v502_cache/close.py'
    library=dict(sha=sha)
    tree=ast.parse((HERE/'native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache/initial_prepare.py').read_text())
    function=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='derive')
    exec(compile(ast.Module(body=[function],type_ignores=[]),'<pure-closure-derivation>','exec'),library)
    proof=library['derive'](original,PREP/'close.py',[
        ("'M16_K16_V512'","'M32_W8_V512'"),
        ('else dict(num_warps=4,num_stages=1)','else dict(num_warps=8,num_stages=3)'),
        ("assert row['grid']==([17,1] if row['label']=='M32_control' else [33,1])",
         "assert row['grid']==[17,1]"),
        ('runs_global_M16_K16_compile_CPU_v502_cache','runs_global_M32_W8_compile_CPU_v628')])
    with (PREP/'closure_derivation_v629.json').open('x') as stream:
        stream.write(json.dumps(dict(passed=True,derivation=proof,
            scope='Only candidate label/expected warp-stage/grid binding and archive namespace differ. '
                  'Original terminal receipt/source hashes, hidden-device policy, both targets, '
                  'BF16/FP32 MMA, artifact hashes, fit eligibility and complete retention remain. '
                  'Execute after terminal CPU compile with one idle CPU/512MiB/45s; no GPU or Triton import.'),indent=2)+'\n')
    print(json.dumps(dict(prepared=True,compile_receipt_required=True,GPU_admitted=False)))
