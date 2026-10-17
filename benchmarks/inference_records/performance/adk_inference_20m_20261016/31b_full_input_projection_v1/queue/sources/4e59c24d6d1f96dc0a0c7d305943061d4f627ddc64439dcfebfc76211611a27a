import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import inference_qat_full_input_probe as probe


def model_config():
    return SimpleNamespace(dtype=torch.bfloat16,quantization='compressed-tensors',
        hf_text_config=SimpleNamespace(hidden_size=5376,num_hidden_layers=60,intermediate_size=21504),
        hf_config=SimpleNamespace(quantization_config=dict(format='pack-quantized',
            config_groups=dict(group_0=dict(weights=dict(group_size=32,num_bits=4,symmetric=True))))))


def test_original_precision_quantization_and_topology_guards():
    for tp,pp in [(1,6),(2,3)]:
        probe.configuration(model_config(),SimpleNamespace(tensor_parallel_size=tp,pipeline_parallel_size=pp,data_parallel_size=1),None)
    for change in [dict(tensor_parallel_size=4),dict(pipeline_parallel_size=2),dict(data_parallel_size=2)]:
        parallel=SimpleNamespace(**(dict(tensor_parallel_size=2,pipeline_parallel_size=3,data_parallel_size=1)|change))
        with pytest.raises(ValueError,match='original Gemma31B'):probe.configuration(model_config(),parallel,None)
    model=model_config();model.hf_config.quantization_config['config_groups']['group_0']['weights']['group_size']=128
    with pytest.raises(ValueError,match='original Gemma31B'):
        probe.configuration(model,SimpleNamespace(tensor_parallel_size=2,pipeline_parallel_size=3,data_parallel_size=1),None)


def test_constructor_patch_restores_native_symbol_on_failure(monkeypatch):
    from vllm.model_executor.models import gemma4
    native=gemma4.RowParallelLinear
    worker=object.__new__(probe.FullInputProbeWorker)
    worker.parallel_config=SimpleNamespace(tensor_parallel_size=2)
    def fail(self,**kwargs):
        assert gemma4.RowParallelLinear is probe.FullInputParallelLinear
        raise RuntimeError('simulated model loading failure')
    monkeypatch.setattr(probe.NativeProbeWorker,'load_model',fail)
    with pytest.raises(RuntimeError,match='simulated'):worker.load_model()
    assert gemma4.RowParallelLinear is native


def test_wrapper_selects_only_candidate_phase_and_restores_LLM(monkeypatch,tmp_path):
    import vllm
    created=[];rpc=[]
    class Model:
        def collective_rpc(self,method,args):rpc.append((method,args))
    def construct(**kwargs):created.append(kwargs);return Model()
    monkeypatch.setattr(vllm,'LLM',construct)
    def native(args,spec):
        args.output.mkdir();vllm.LLM(worker_cls='must_be_replaced');assert args.phase in ('capture','tp2')
    monkeypatch.setattr(probe.original,'worker',native)
    monkeypatch.setattr(probe,'attention_reference',lambda *a:None)
    for phase in ('capture','native_tp2','full_input'):
        args=SimpleNamespace(output=tmp_path/phase,phase=phase,common=tmp_path/'capture/common')
        probe.worker(args,{})
        assert args.phase==phase and vllm.LLM is construct
    assert [c['worker_cls'] for c in created]==[
        'inference_qat_full_input_probe.NativeProbeWorker','inference_qat_full_input_probe.NativeProbeWorker',
        'inference_qat_full_input_probe.FullInputProbeWorker']
    assert len(rpc)==3 and all(r[0]=='operation_timings' for r in rpc)


def test_three_bounded_launches_require_all_six_common_inputs(monkeypatch,tmp_path):
    from benchmarks.training_perf.gpu_queue import UUIDS
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES',','.join(UUIDS));monkeypatch.setattr(probe,'baseline_ready',lambda *a:None)
    monkeypatch.setattr(probe.tempfile,'mkdtemp',lambda **kw:str(tmp_path/'ipc'));(tmp_path/'ipc').mkdir()
    launches=[]
    def launch(command,env,**kwargs):
        phase=command[command.index('--phase')+1];output=Path(command[command.index('--output')+1]);output.mkdir()
        assert kwargs['timeout']==400 and kwargs['check'] and env['VLLM_ENABLE_V1_MULTIPROCESSING']=='0'
        assert all(env[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','TORCHINDUCTOR_COMPILE_THREADS'))
        if phase=='capture':
            (output/'common').mkdir()
            for key in probe.KEYS:(output/'common'/f'layer{key}.pt').write_bytes(b'CPU_STUB_ONLY')
        (output/'full_input_probe.json').write_text(json.dumps(dict(completed=True,phase=phase)))
        launches.append(phase)
    monkeypatch.setattr(probe.subprocess,'run',launch)
    args=SimpleNamespace(output=tmp_path/'out',spec=tmp_path/'spec.json')
    probe.run(args,dict(source_sha256={},baseline_job='unused',baseline_audit='unused'))
    assert launches==['capture','native_tp2','full_input']
    assert not json.loads((args.output/'completion.json').read_text())['full_quality_qualified']
