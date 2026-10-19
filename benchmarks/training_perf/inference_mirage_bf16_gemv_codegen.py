"""Isolated Mirage B1 GEMV lowering with FP32 products and tree reductions.

This candidate changes reduction order, retains the same BF16 values and final
BF16 output, and requires independent numerical, performance and quality gates.
"""
import argparse
import json
import os
from pathlib import Path

from inference_mirage_fp8_codegen import build,patched,sha


def simt(name,original):
    source=patched(name,original)
    if name=='src/threadblock/matmul.cc':
        old='''A.data_type == type::DT_FLOAT8 &&
                        B.data_type == type::DT_FLOAT8'''
        assert source.count(old)==1
        return source.replace(old,'''((A.data_type == type::DT_FLOAT8 && B.data_type == type::DT_FLOAT8) ||
                     (A.data_type == type::DT_BFLOAT16 && B.data_type == type::DT_BFLOAT16 &&
                      A.dim[A.num_dims - 2] == 1))''')
    old='bool scalar_scale = stensor.data_type == type::DT_FLOAT32 &&'
    assert source.count(old)==1
    source=source.replace(old,'''bool scalar_scale = (stensor.data_type == type::DT_FLOAT32 ||
                         stensor.data_type == type::DT_BFLOAT16) &&''')
    old='''        code.e("$ = tl.dot($, $)",
               fmt("stensor$", output.guid),
               input0.data_type == type::DT_FLOAT8
                   ? fmt("stensor$", input0.guid)
                   : fmt("stensor$.to(tl.float32)", input0.guid),
               input1.data_type == type::DT_FLOAT8
                   ? fmt("stensor$", input1.guid)
                   : fmt("stensor$.to(tl.float32)", input1.guid));'''
    assert source.count(old)==2
    return source.replace(old,'''        if (input0.data_type == type::DT_BFLOAT16 &&
            input1.data_type == type::DT_BFLOAT16 && input0.dim[input0.num_dims - 2] == 1) {
          code.e("$ = tl.sum(tl.trans($.to(tl.float32)) * $.to(tl.float32), axis=1)[None, :]",
                 fmt("stensor$", output.guid), fmt("stensor$", input1.guid),
                 fmt("stensor$", input0.guid));
        } else {
'''+old+'''
        }''')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('CPU compiler build only')
    build(args.base,args.output,patcher=simt)
    (args.output/'gemv_contract.json').write_text(json.dumps(dict(source_sha256=sha(Path(__file__)),
        gpu_executed=False,arithmetic='Same represented BF16 inputs/weights, FP32 products and perK128 tree sum, FP32 accumulation, finalBF16 store. Reduction order differs from native; unchanged numerical and model-quality gates required.',
        scope='CPU build only; no speed, quality or model-admission qualification.'),indent=2)+'\n')
