"""Fresh provenance for the unchanged native-repack/v3 decoded-word canary."""
import ast
from pathlib import Path
from types import FunctionType

try:
    from . import large_sft_marlin_weight_decode_probe as parent
    from . import large_sft_marlin_weight_decode_v3 as candidate
except ImportError:
    import large_sft_marlin_weight_decode_probe as parent
    import large_sft_marlin_weight_decode_v3 as candidate


def geometry():
    import numpy as np
    import torch
    path=Path(__file__).parents[1]/'.venv/lib/python3.12/site-packages/vllm/model_executor/layers/quantization/utils/marlin_utils_test.py'
    tree=ast.parse(path.read_text());scope=dict(torch=torch,np=np,GPTQ_MARLIN_TILE=16)
    names={'get_weight_perm','marlin_permute_weights'}
    exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),str(path),'exec'),scope)
    inverse,scale_inverse=candidate.parent.parent.permutations()
    assert inverse==torch.argsort(scope['get_weight_perm'](4,False)).tolist()
    for n,k in ((64,32),(512,128)):
        expected=torch.arange(n*k).reshape(n,k)
        shuffled=scope['marlin_permute_weights'](expected.T.contiguous(),k,n,scope['get_weight_perm'](4,False))
        # Read the same two contiguous packed tiles as the actual v3 kernel.
        for row in range(0,n,64):
            for column in range(0,k,32):
                base=(column//32)*2*(n*2)+(row//64)*128
                flat=shuffled.flatten()
                tile=torch.cat([flat[base*8:base*8+1024],flat[(base+n*2)*8:(base+n*2)*8+1024]])
                restored=tile.reshape(*([2]*11)).permute(candidate.TILE_AXES).reshape(64,32)
                assert torch.equal(restored,expected[row:row+64,column:column+32])
    words=torch.arange(65536,dtype=torch.int32).to(torch.int16).reshape(-1,64)
    permutation=[i+8*j for i in range(8) for j in range(8)]
    assert torch.equal(words[:,permutation][:,scale_inverse],words)
    return dict(primary_reference=dict(path=str(path),sha256=parent.base.sha(path)),
        all_65536_scale_storage_words_exact=True,all_v3_tile_coordinates_exact=True,
        grouped_offset_geometry_exact=True,GPU_stage_or_model_admitted=False,
        scope='CPU storage permutation only; native CUDA repack, BF16 arithmetic and costs require the unchanged GPU canary.')


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['Marlin_64x32_decoder_v3'] is True and plan['fresh_restart'] is True
    proof=parent.base.read(plan['marlin_CPU_geometry']['path'])
    assert proof['all_v3_tile_coordinates_exact'] and proof['grouped_offset_geometry_exact']
    tested=plan['tested_decoder_source']
    assert Path(tested['path']).resolve()==Path(candidate.__file__).resolve()
    assert parent.base.sha(tested['path'])==tested['sha256']
    assert plan['maximum_decode_to_raw_cost_ratio']==1.0
    return plan


main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'__doc__':__doc__,
    'candidate':candidate,'validate_plan':validate_plan},'main')


if __name__=='__main__':main()
