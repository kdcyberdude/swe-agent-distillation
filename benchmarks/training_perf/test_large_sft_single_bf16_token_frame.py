import ast

from benchmarks.training_perf import large_sft_single_bf16_token_frame as frame
from benchmarks.training_perf import large_sft_single_bf16_token_probe as probe


def test_real_forward_and_PDS_sources_omit_only_the_global_low_part():
    for original in (frame.parent.native_pack.source(),frame.parent.global_layer.current.source()):
        changed=frame.transform(original)
        assert changed.replace(frame.single.AFTER,frame.single.BEFORE,1)==original
        node=next(n for n in ast.walk(ast.parse(changed)) if isinstance(n,ast.FunctionDef) and n.name=='product')
        calls=[];scope=dict(window=None,mm=lambda a,b:calls.append((a,b)) or a*b)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'<actual-product>','exec'),scope)
        assert scope['product'](2,3,5)==10 and calls==[(2,5)]
    assert '_single_transform(current.source())' in frame.source()
    assert '_single_transform(_native_pack.source())' in frame.source()


def test_real_probe_uses_own_full_operation_and_keeps_both_FP64_groups_and_zero():
    source=probe.source()
    assert '_full_reference(torch,q,k,v,incoming)' in source
    assert 'for head in (0,3):' in source and 'capture.operation_errors' in source
    assert 'not row[\'significant_outlier_count\']' in source
    assert "len(report['checks'])==2*32*4" in source
    assert "execute(candidate.provider,'single_token_zero',native,zero=True)" in source
    assert 'expected_heads=4' in source and 'layer.partitioned_step' not in source
