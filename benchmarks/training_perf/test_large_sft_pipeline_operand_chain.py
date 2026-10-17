import builtins
import inspect
from types import FunctionType,SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_pipeline_operand_chain as candidate


def test_real_native_initializer_and_same_operand_chain_callback_are_composed_once():
    captured=[]
    def final(source,filename,mode):
        captured.append(source);return builtins.compile(source,filename,mode)
    compiler=FunctionType(candidate.compile_chain.__code__,{**vars(candidate),
        'builtins':SimpleNamespace(compile=final)},'compile_chain')
    compiler(inspect.getsource(candidate.actual.cached.parent.local.run),'native_chain','exec')
    assert len(captured)==1;source=captured[0]
    assert 'assert card==3' in source
    assert "elif source is None and name.endswith('layer_scalar')" in source
    assert "value=torch.zeros(target.shape,dtype=torch.float32)" in source
    assert "root=_actual_case.load_tensor(plan,'root').cuda()" in source
    assert "incoming=_actual_case.load_tensor(plan,'incoming').cuda()" in source
    assert source.count('_native_chain(locals())\n    return')==1
    assert "_actual_case.adapter_digest(torch,policy,plan)" in source


def test_chain_rejects_an_input_case_without_the_sampled_decoder_evidence(monkeypatch):
    data=dict(schema='large_sft_actual_pipeline_chain21_27_case_v1',layers=list(candidate.INDICES),
        checkpoint_identity={},document=2,total_tokens=32212,tensors={},output_boundary={'path':'output','sha256':'bound'},
        pipeline_capture_readout={'path':'capture','sha256':'bound'},pipeline_operand_local_readout={'path':'local','sha256':'bound'},parameters=[])
    monkeypatch.setattr(candidate.base,'sha',lambda _: 'bound')
    monkeypatch.setattr(candidate.actual,'case',lambda _:data)
    monkeypatch.setattr(candidate.base,'read',lambda _:dict(all_native_full_decoder_gX_and_LoRA_correspondences_exact=False,all_token_replays_exact_own_native_control=True))
    with pytest.raises(AssertionError):candidate.verify_case(dict(actual_native_case={'path':'case','sha256':'bound'},physical_gpu=3,checkpoint_identity={}))
